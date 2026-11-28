import Foundation

public struct SweepConfiguration: Equatable {
    public var startFrequency: Double
    public var endFrequency: Double
    public var duration: Double
    public var sampleRate: Double
    public var fadeDuration: Double
    /// Linear peak amplitude of the played sweep (0...1).
    public var amplitude: Double

    public init(startFrequency: Double = 20, endFrequency: Double = 16000, duration: Double = 10,
                sampleRate: Double = 48000, fadeDuration: Double = 0.1, amplitude: Double = 0.25) {
        self.startFrequency = startFrequency
        self.endFrequency = min(endFrequency, sampleRate * 0.45)
        self.duration = duration
        self.sampleRate = sampleRate
        self.fadeDuration = fadeDuration
        self.amplitude = amplitude
    }
}

/// A Farina exponential sine sweep with its matching inverse filter.
public struct SweepSignal {
    public let configuration: SweepConfiguration
    /// The sweep as played (amplitude applied, raised-cosine fades applied).
    public let samples: [Double]
    /// Time-reversed sweep with a -6 dB/oct amplitude envelope (unit-amplitude basis).
    public let inverseFilter: [Double]
    /// Peak of conv(unitSweep, inverseFilter); dividing by it makes a delta response peak at 1.0.
    public let normalization: Double

    /// Scale applied to raw deconvolution output so a unit delta yields a unit peak.
    public var deconvolutionScale: Double { 1.0 / (normalization * configuration.amplitude) }

    /// Playback buffer with silence before and after the sweep.
    public func playbackSignal(leadIn: Double, tail: Double) -> [Double] {
        let fs = configuration.sampleRate
        return [Double](repeating: 0, count: Int(leadIn * fs)) + samples + [Double](repeating: 0, count: Int(tail * fs))
    }
}

public enum SweepGenerator {
    public static func make(_ cfg: SweepConfiguration) -> SweepSignal {
        let fs = cfg.sampleRate
        let n = Int((cfg.duration * fs).rounded())
        let w1 = 2 * Double.pi * cfg.startFrequency
        let w2 = 2 * Double.pi * cfg.endFrequency
        let logRatio = log(w2 / w1)
        let k = w1 * cfg.duration / logRatio
        let l = cfg.duration / logRatio

        let fadeSamples = max(1, min(Int(cfg.fadeDuration * fs), n / 4))
        var unit = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let t = Double(i) / fs
            var v = sin(k * (exp(t / l) - 1))
            if i < fadeSamples {
                v *= 0.5 * (1 - cos(Double.pi * Double(i) / Double(fadeSamples)))
            } else if i >= n - fadeSamples {
                v *= 0.5 * (1 - cos(Double.pi * Double(n - 1 - i) / Double(fadeSamples)))
            }
            unit[i] = v
        }

        // Inverse filter: time-reversed sweep, amplitude decaying at -6 dB/octave
        // (exp(-t/L) reaches w1/w2 at t = T).
        var inverse = [Double](repeating: 0, count: n)
        for i in 0..<n {
            inverse[i] = unit[n - 1 - i] * exp(-Double(i) / (fs * l))
        }

        let reference = DSPMath.convolve(unit, inverse)
        var peak = 0.0
        for v in reference { peak = max(peak, abs(v)) }

        return SweepSignal(configuration: cfg,
                           samples: unit.map { $0 * cfg.amplitude },
                           inverseFilter: inverse,
                           normalization: max(peak, 1e-12))
    }
}

public struct DeconvolutionResult {
    /// Full linear convolution of the recording with the inverse filter.
    public let full: [Double]
    /// Index in `full` corresponding to time zero (a delta at recording sample d peaks at zeroIndex + d).
    public let zeroIndex: Int
    public let recordingLength: Int

    /// Number of fully valid impulse-response samples (later samples are truncated sums).
    public var validLength: Int { max(0, recordingLength - (zeroIndex + 1) + 1) }

    /// Impulse response h[i], i >= 0 measured from the start of the recording.
    public func impulseResponse(length: Int? = nil) -> [Double] {
        let available = min(validLength, max(0, full.count - zeroIndex))
        let count = min(length ?? available, available)
        guard count > 0 else { return [] }
        return Array(full[zeroIndex..<(zeroIndex + count)])
    }

    /// Everything before time zero (non-linear distortion products land here).
    public func preRoll(length: Int) -> [Double] {
        let start = max(0, zeroIndex - length)
        return Array(full[start..<zeroIndex])
    }
}

public enum Deconvolver {
    /// Deconvolves a recording of the sweep response using FFT convolution with the inverse filter.
    public static func deconvolve(recording: [Double], sweep: SweepSignal) -> DeconvolutionResult {
        var y = DSPMath.convolve(recording, sweep.inverseFilter)
        let scale = sweep.deconvolutionScale
        for i in 0..<y.count { y[i] *= scale }
        return DeconvolutionResult(full: y, zeroIndex: sweep.inverseFilter.count - 1, recordingLength: recording.count)
    }
}
