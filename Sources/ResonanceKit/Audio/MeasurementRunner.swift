import Foundation
import AVFoundation
import AudioToolbox
import CoreAudio

public func resonanceLog(_ msg: @autoclosure () -> String) {
    guard ProcessInfo.processInfo.environment["RESONANCE_DEBUG"] != nil else { return }
    FileHandle.standardError.write(Data((String(format: "[%.2f] ", Date().timeIntervalSince1970.truncatingRemainder(dividingBy: 1000)) + msg() + "\n").utf8))
}

public enum SweepLength: Double, CaseIterable, Identifiable {
    case fiveSeconds = 5
    case tenSeconds = 10
    public var id: Double { rawValue }
    public var label: String { "\(Int(rawValue)) s" }
}

/// Plays the sweep through the chosen output device while recording the built-in mic.
public final class MeasurementRunner {
    public struct Progress {
        public var phase: String
        public var fraction: Double
        public var levelDB: Double
    }

    private let outputDevice: AudioDevice?
    public var onProgress: ((Progress) -> Void)?

    public init(outputDevice: AudioDevice?) { self.outputDevice = outputDevice }

    /// Records one sweep and returns the raw microphone recording plus the sweep used.
    public func record(sweepLength: SweepLength, level: Double, eq: [PEQFilter] = []) async throws -> (recording: [Double], sweep: SweepSignal) {
        guard await MicCapture.requestAccess() else { throw CaptureError.permissionDenied }
        guard AudioDevices.builtInMicrophone() != nil else { throw CaptureError.noBuiltInMicrophone }

        resonanceLog("runner: begin")
        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        engine.attach(player)
        if let device = outputDevice {
            try engine.outputNode.auAudioUnit.setDeviceID(device.id)
        }
        let fs = engine.outputNode.outputFormat(forBus: 0).sampleRate
        resonanceLog("runner: output fs=\(fs)")
        let config = SweepConfiguration(duration: sweepLength.rawValue, sampleRate: fs, amplitude: level)
        let sweep = SweepGenerator.make(config)
        let leadIn = 0.6, tail = 3.5
        var playback = sweep.playbackSignal(leadIn: leadIn, tail: tail)
        if !eq.isEmpty { playback = BiquadCascade(filters: eq, sampleRate: fs).process(playback) }

        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: fs, channels: 1, interleaved: false),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(playback.count)) else {
            throw CaptureError.playbackFailed("could not create buffer")
        }
        buffer.frameLength = AVAudioFrameCount(playback.count)
        let ptr = buffer.floatChannelData![0]
        for i in 0..<playback.count { ptr[i] = Float(playback[i]) }
        engine.connect(player, to: engine.mainMixerNode, format: format)
        engine.mainMixerNode.outputVolume = 1.0

        let capture = MicCapture(sampleRate: fs)
        let limiter = RateLimiter(interval: 0.1)
        capture.onBlock = { [weak self] level, _ in
            guard limiter.ready() else { return }
            self?.onProgress?(Progress(phase: "Recording", fraction: -1, levelDB: level))
        }
        try capture.start()
        resonanceLog("runner: capture started")
        guard await capture.waitUntilRunning() else {
            _ = capture.stop()
            throw CaptureError.noAudioReceived
        }
        resonanceLog("runner: mic running")
        try await Task.sleep(nanoseconds: 400_000_000)
        engine.prepare()
        do { try engine.start() } catch {
            _ = capture.stop()
            throw CaptureError.playbackFailed(error.localizedDescription)
        }
        player.scheduleBuffer(buffer, at: nil, options: [], completionCallbackType: .dataPlayedBack) { _ in }
        player.play()
        resonanceLog("runner: playing \(playback.count) samples")

        let total = Double(playback.count) / fs
        let start = Date()
        while Date().timeIntervalSince(start) < total + 0.5 {
            try await Task.sleep(nanoseconds: 100_000_000)
            let elapsed = Date().timeIntervalSince(start)
            onProgress?(Progress(phase: elapsed < leadIn + sweepLength.rawValue ? "Playing sweep" : "Capturing room decay",
                                 fraction: min(1, elapsed / total), levelDB: -120))
            if Task.isCancelled { break }
        }
        player.stop()
        engine.stop()
        resonanceLog("runner: stopping")
        let recording = capture.stop()
        resonanceLog("runner: recorded \(recording.count) samples")
        guard recording.count > Int(total * fs * 0.9) else { throw CaptureError.noAudioReceived }
        return (recording, sweep)
    }
}

/// Listens on the built-in mic for a clap and returns the captured impulse.
public final class ClapListener {
    private var capture: MicCapture?
    public var onLevel: ((Double) -> Void)?

    public init() {}

    public func waitForClap(sampleRate: Double = 48000, timeout: TimeInterval = 60) async throws -> ImpulseResponse {
        guard await MicCapture.requestAccess() else { throw CaptureError.permissionDenied }
        let cap = MicCapture(sampleRate: sampleRate)
        capture = cap
        let box = ClapBox(detector: ClapDetector(sampleRate: sampleRate))
        let limiter = RateLimiter(interval: 0.1)
        cap.onBlock = { [weak self] level, block in
            if limiter.ready() { self?.onLevel?(level) }
            box.feed(block)
        }
        try cap.start()
        guard await cap.waitUntilRunning() else { _ = cap.stop(); throw CaptureError.noAudioReceived }
        let start = Date()
        while box.result == nil && Date().timeIntervalSince(start) < timeout && !Task.isCancelled {
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        _ = cap.stop()
        capture = nil
        guard let clap = box.result else { throw CaptureError.noAudioReceived }
        return ImpulseResponse(samples: clap, sampleRate: sampleRate)
    }

    private final class ClapBox {
        private var detector: ClapDetector
        private let lock = NSLock()
        private var stored: [Double]?
        init(detector: ClapDetector) { self.detector = detector }
        func feed(_ block: [Double]) {
            lock.lock(); defer { lock.unlock() }
            if stored == nil, let r = detector.process(block) { stored = r }
        }
        var result: [Double]? { lock.lock(); defer { lock.unlock() }; return stored }
    }
}
