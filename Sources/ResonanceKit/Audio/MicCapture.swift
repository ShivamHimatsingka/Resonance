import Foundation
import AVFoundation
import CoreMedia

public enum CaptureError: LocalizedError {
    case noBuiltInMicrophone
    case permissionDenied
    case deviceUnavailable
    case noAudioReceived
    case playbackFailed(String)

    public var errorDescription: String? {
        switch self {
        case .noBuiltInMicrophone: return "This Mac has no built-in microphone. Resonance measures with the built-in mic only."
        case .permissionDenied: return "Microphone access was denied. Enable Resonance in System Settings → Privacy & Security → Microphone."
        case .deviceUnavailable: return "The built-in microphone could not be opened."
        case .noAudioReceived: return "No audio arrived from the microphone."
        case .playbackFailed(let m): return "Playback failed: \(m)"
        }
    }
}

/// Records the Mac's built-in microphone through AVCaptureSession (independent of the playback device,
/// so speakers can be any external output). Delivers mono Float64 samples at `sampleRate`.
public final class MicCapture: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    public let sampleRate: Double
    private let session = AVCaptureSession()
    private let output = AVCaptureAudioDataOutput()
    private let queue = DispatchQueue(label: "resonance.mic", qos: .userInteractive)
    private let lock = NSLock()
    private var samples: [Double] = []

    /// Called on the capture queue with peak level (dBFS) and the new samples.
    public var onBlock: ((Double, [Double]) -> Void)?

    public init(sampleRate: Double) {
        self.sampleRate = sampleRate
        super.init()
    }

    /// Current microphone authorization without prompting.
    public static var authorizationStatus: AVAuthorizationStatus { AVCaptureDevice.authorizationStatus(for: .audio) }

    public static func requestAccess() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .audio)
        default: return false
        }
    }

    public func start() throws {
        guard let mic = AudioDevices.builtInMicrophone() else { throw CaptureError.noBuiltInMicrophone }
        guard let device = AVCaptureDevice(uniqueID: mic.uid) else { throw CaptureError.deviceUnavailable }
        let input = try AVCaptureDeviceInput(device: device)
        session.beginConfiguration()
        guard session.canAddInput(input), session.canAddOutput(output) else {
            session.commitConfiguration()
            throw CaptureError.deviceUnavailable
        }
        session.addInput(input)
        session.addOutput(output)
        output.audioSettings = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: sampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ]
        output.setSampleBufferDelegate(self, queue: queue)
        session.commitConfiguration()
        lock.lock(); samples.removeAll(keepingCapacity: true); lock.unlock()
        session.startRunning()
    }

    /// Waits (without blocking a thread) until the first audio buffer has arrived, or the timeout passes.
    public func waitUntilRunning(timeout: TimeInterval = 3) async -> Bool {
        let start = Date()
        while Date().timeIntervalSince(start) < timeout {
            if capturedCount > 0 { return true }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        return capturedCount > 0
    }

    public var capturedCount: Int {
        lock.lock(); defer { lock.unlock() }
        return samples.count
    }

    public func stop() -> [Double] {
        session.stopRunning()
        output.setSampleBufferDelegate(nil, queue: nil)
        for i in session.inputs { session.removeInput(i) }
        for o in session.outputs { session.removeOutput(o) }
        queue.sync {}
        lock.lock(); defer { lock.unlock() }
        let out = samples
        samples.removeAll()
        return out
    }

    public func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let format = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(format),
              let block = CMSampleBufferGetDataBuffer(sampleBuffer) else { return }
        let asbd = asbdPtr.pointee
        var length = 0
        var pointer: UnsafeMutablePointer<Int8>?
        guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil, totalLengthOut: &length, dataPointerOut: &pointer) == kCMBlockBufferNoErr,
              let base = pointer else { return }
        let channels = max(1, Int(asbd.mChannelsPerFrame))
        let isFloat = asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0
        let bytesPerSample = max(1, Int(asbd.mBitsPerChannel) / 8)
        let frames = length / (bytesPerSample * channels)
        guard frames > 0 else { return }
        var chunk = [Double](repeating: 0, count: frames)
        if isFloat && bytesPerSample == 4 {
            base.withMemoryRebound(to: Float.self, capacity: frames * channels) { p in
                for i in 0..<frames { chunk[i] = Double(p[i * channels]) }
            }
        } else if !isFloat && bytesPerSample == 2 {
            base.withMemoryRebound(to: Int16.self, capacity: frames * channels) { p in
                for i in 0..<frames { chunk[i] = Double(p[i * channels]) / 32768 }
            }
        } else { return }
        if abs(asbd.mSampleRate - sampleRate) > 1 { chunk = MicCapture.resample(chunk, from: asbd.mSampleRate, to: sampleRate) }
        var peak = 0.0
        for v in chunk { peak = max(peak, abs(v)) }
        lock.lock()
        samples.append(contentsOf: chunk)
        lock.unlock()
        onBlock?(Num.db(amplitude: peak), chunk)
    }

    /// Linear-interpolation resampler, only used if the device ignores the requested rate.
    static func resample(_ x: [Double], from: Double, to: Double) -> [Double] {
        guard !x.isEmpty else { return x }
        let n = Int(Double(x.count) * to / from)
        return (0..<n).map { i in
            let pos = Double(i) * from / to
            let k = min(Int(pos), x.count - 1)
            let k1 = min(k + 1, x.count - 1)
            let f = pos - Double(k)
            return x[k] * (1 - f) + x[k1] * f
        }
    }
}


/// Limits how often a callback fires (audio buffers arrive ~100 times a second; the UI needs ~10).
public final class RateLimiter {
    private let interval: TimeInterval
    private var last: TimeInterval = 0
    private let lock = NSLock()

    public init(interval: TimeInterval = 0.1) { self.interval = interval }

    public func ready() -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock(); defer { lock.unlock() }
        if now - last >= interval { last = now; return true }
        return false
    }
}
