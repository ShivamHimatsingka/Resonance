import Foundation
import AVFoundation
import Accelerate
import os

public enum AuditionSource: Equatable {
    case pinkNoise
    case musicLoop
    case file(URL)
    /// Pre-rendered A/B pair (current room vs treated room) at `sampleRate`, looped.
    case room(current: [Float], treated: [Float], sampleRate: Double)

    public var label: String {
        switch self {
        case .pinkNoise: return "Pink noise"
        case .musicLoop: return "Strings, bass & drums"
        case .file(let u): return u.lastPathComponent
        case .room: return "Room simulation"
        }
    }
}

/// Real-time biquad cascade (vDSP) shared between the UI thread (coefficient updates) and the audio thread.
final class EQProcessor {
    private var setup: vDSP_biquad_SetupD?
    private var sections = 0
    private var delay: [Double] = [0, 0]
    private var lock = os_unfair_lock()
    private var input = [Double](repeating: 0, count: 8192)
    private var output = [Double](repeating: 0, count: 8192)

    deinit { if let s = setup { vDSP_biquad_DestroySetupD(s) } }

    var activeSections: Int { sections }

    func update(filters: [PEQFilter], sampleRate: Double) {
        let active = filters.filter { $0.enabled && abs($0.gainDB) > 0.01 }
        var coeffs: [Double] = []
        for f in active {
            let c = f.coefficients(sampleRate: sampleRate)
            coeffs += [c.b0, c.b1, c.b2, c.a1, c.a2]
        }
        let newSetup: vDSP_biquad_SetupD? = active.isEmpty ? nil : vDSP_biquad_CreateSetupD(coeffs, vDSP_Length(active.count))
        os_unfair_lock_lock(&lock)
        let old = setup
        setup = newSetup
        if sections != active.count { delay = [Double](repeating: 0, count: 2 * active.count + 2) }
        sections = active.count
        os_unfair_lock_unlock(&lock)
        if let o = old { vDSP_biquad_DestroySetupD(o) }
    }

    /// Writes the filtered signal to `out`; returns false (and copies the dry signal) if no filters or the lock is busy.
    func process(_ inp: UnsafePointer<Float>, _ out: UnsafeMutablePointer<Float>, frames: Int) -> Bool {
        guard frames <= input.count, os_unfair_lock_trylock(&lock) else {
            for i in 0..<frames { out[i] = inp[i] }
            return false
        }
        defer { os_unfair_lock_unlock(&lock) }
        guard let s = setup, sections > 0 else {
            for i in 0..<frames { out[i] = inp[i] }
            return false
        }
        for i in 0..<frames { input[i] = Double(inp[i]) }
        vDSP_biquadD(s, &delay, input, 1, &output, 1, vDSP_Length(frames))
        for i in 0..<frames { out[i] = Float(output[i]) }
        return true
    }
}

/// Real-time A/B audition: generates (or plays) a test signal, optionally through the Auto-PEQ filters,
/// with a click-free 25 ms crossfade between "Raw room" and "Corrected".
public final class AuditionEngine {
    private let engine = AVAudioEngine()
    private var node: AVAudioSourceNode?
    private let eq = EQProcessor()
    private var pink = PinkNoiseGenerator()
    private var music: MusicLoop?
    private var fileSamples: [Float] = []
    private var roomA: [Float] = []
    private var roomB: [Float] = []
    private var filePosition = 0
    private var sampleRate = 48000.0
    private var dry = [Float](repeating: 0, count: 8192)
    private var wet = [Float](repeating: 0, count: 8192)
    private var mix: Float = 0
    private var sourceKind = 0 // 0 pink, 1 music, 2 file

    public private(set) var isRunning = false
    /// true = filters active ("Corrected"), false = bypass ("Raw room").
    public var corrected = false
    /// Output gain in dB relative to full scale for the test signal.
    public var levelDB = -26.0
    /// Peak output level (linear) since last read; used by the UI meter.
    public private(set) var peak: Float = 0

    public init() {}

    public func setFilters(_ filters: [PEQFilter]) { eq.update(filters: filters, sampleRate: sampleRate) }

    public func start(source: AuditionSource, outputDevice: AudioDevice?, filters: [PEQFilter]) throws {
        stop()
        if let d = outputDevice { try engine.outputNode.auAudioUnit.setDeviceID(d.id) }
        sampleRate = engine.outputNode.outputFormat(forBus: 0).sampleRate
        eq.update(filters: filters, sampleRate: sampleRate)
        switch source {
        case .pinkNoise: sourceKind = 0
        case .musicLoop: sourceKind = 1; music = MusicLoop(sampleRate: sampleRate)
        case .file(let url): sourceKind = 2; fileSamples = try AuditionEngine.loadMono(url: url, sampleRate: sampleRate); filePosition = 0
        case .room(let a, let b, let rate):
            sourceKind = 3
            roomA = rate == sampleRate ? a : AuditionEngine.resampleFloat(a, from: rate, to: sampleRate)
            roomB = rate == sampleRate ? b : AuditionEngine.resampleFloat(b, from: rate, to: sampleRate)
            filePosition = 0
        }
        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false) else { return }
        let n = AVAudioSourceNode(format: format) { [weak self] _, _, frameCount, list -> OSStatus in
            guard let self else { return noErr }
            let abl = UnsafeMutableAudioBufferListPointer(list)
            guard let out = abl[0].mData?.assumingMemoryBound(to: Float.self) else { return noErr }
            var done = 0
            let total = Int(frameCount)
            while done < total {
                let chunk = min(8192, total - done)
                self.render(out + done, frames: chunk)
                done += chunk
            }
            return noErr
        }
        node = n
        engine.attach(n)
        engine.connect(n, to: engine.mainMixerNode, format: format)
        engine.prepare()
        try engine.start()
        isRunning = true
    }

    public func stop() {
        guard isRunning || node != nil else { return }
        engine.stop()
        if let n = node { engine.detach(n) }
        node = nil
        isRunning = false
        peak = 0
    }

    public func takePeak() -> Float {
        let p = peak
        peak = 0
        return p
    }

    private func render(_ out: UnsafeMutablePointer<Float>, frames: Int) {
        let gain = Float(pow(10, levelDB / 20))
        if sourceKind == 3 {
            let n = max(1, min(roomA.count, roomB.count))
            for i in 0..<frames {
                dry[i] = roomA[filePosition % n] * gain * 2
                wet[i] = roomB[filePosition % n] * gain * 2
                filePosition = (filePosition + 1) % n
            }
        } else {
        dry.withUnsafeMutableBufferPointer { d in
            let base = d.baseAddress!
            switch sourceKind {
            case 0: pink.render(base, frames: frames, gain: gain * 2.2)
            case 1: music?.render(base, frames: frames, gain: gain * 2.5)
            default:
                if fileSamples.isEmpty { for i in 0..<frames { base[i] = 0 } } else {
                    for i in 0..<frames {
                        base[i] = fileSamples[filePosition] * gain * 2
                        filePosition += 1
                        if filePosition >= fileSamples.count { filePosition = 0 }
                    }
                }
            }
        }
        _ = dry.withUnsafeBufferPointer { d in
            wet.withUnsafeMutableBufferPointer { w in eq.process(d.baseAddress!, w.baseAddress!, frames: frames) }
        }
        }
        let target: Float = corrected ? 1 : 0
        let rate: Float = 1 / Float(sampleRate * 0.025)
        var localPeak: Float = 0
        for i in 0..<frames {
            if mix < target { mix = min(target, mix + rate) } else if mix > target { mix = max(target, mix - rate) }
            let y = dry[i] * (1 - mix) + wet[i] * mix
            let c = max(-0.98, min(0.98, y))
            out[i] = c
            localPeak = max(localPeak, abs(c))
        }
        if localPeak > peak { peak = localPeak }
    }

    static func resampleFloat(_ x: [Float], from: Double, to: Double) -> [Float] {
        guard !x.isEmpty else { return x }
        let n = Int(Double(x.count) * to / from)
        return (0..<n).map { i in
            let pos = Double(i) * from / to
            let k = min(Int(pos), x.count - 1), k1 = min(k + 1, x.count - 1)
            let f = Float(pos - Double(k))
            return x[k] * (1 - f) + x[k1] * f
        }
    }

    static func loadMono(url: URL, sampleRate: Double) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let inFormat = file.processingFormat
        guard let outFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: inFormat, to: outFormat) else { throw CaptureError.playbackFailed("unsupported audio file") }
        let maxFrames = AVAudioFrameCount(min(file.length, Int64(inFormat.sampleRate * 600)))
        guard let inBuf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: maxFrames) else { throw CaptureError.playbackFailed("file too large") }
        try file.read(into: inBuf, frameCount: maxFrames)
        let cap = AVAudioFrameCount(Double(inBuf.frameLength) * sampleRate / inFormat.sampleRate) + 4096
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: cap) else { throw CaptureError.playbackFailed("conversion failed") }
        var consumed = false
        var error: NSError?
        converter.convert(to: outBuf, error: &error) { _, status in
            if consumed { status.pointee = .endOfStream; return nil }
            consumed = true
            status.pointee = .haveData
            return inBuf
        }
        if let error { throw error }
        guard let ch = outBuf.floatChannelData?[0], outBuf.frameLength > 0 else { throw CaptureError.playbackFailed("empty audio file") }
        return Array(UnsafeBufferPointer(start: ch, count: Int(outBuf.frameLength)))
    }
}
