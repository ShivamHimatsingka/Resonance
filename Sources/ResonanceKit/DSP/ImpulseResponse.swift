import Foundation

/// A room impulse response with the position of the direct sound.
public struct ImpulseResponse {
    public var samples: [Double]
    public var sampleRate: Double
    /// Index of the direct-sound arrival. Used in place of reported hardware latency.
    public var directIndex: Int

    public init(samples: [Double], sampleRate: Double, directIndex: Int? = nil) {
        self.samples = samples
        self.sampleRate = sampleRate
        self.directIndex = directIndex ?? DirectSoundFinder.findDirectIndex(samples, sampleRate: sampleRate)
    }

    public var duration: Double { Double(samples.count) / sampleRate }

    /// Samples from `pre` seconds before the direct sound for `length` seconds after it.
    public func segment(pre: Double, length: Double) -> [Double] {
        let start = max(0, directIndex - Int(pre * sampleRate))
        let end = min(samples.count, directIndex + Int(length * sampleRate))
        guard end > start else { return [] }
        return Array(samples[start..<end])
    }

    /// Seconds after the direct sound.
    public func time(afterDirect index: Int) -> Double { Double(index - directIndex) / sampleRate }
}

public enum DirectSoundFinder {
    /// First sample reaching 25 % of the global peak, refined to the local peak within 0.5 ms.
    public static func findDirectIndex(_ samples: [Double], sampleRate: Double = 48000) -> Int {
        var peak = 0.0
        for v in samples { peak = max(peak, abs(v)) }
        guard peak > 0 else { return 0 }
        let threshold = 0.25 * peak
        var first = 0
        for (i, v) in samples.enumerated() where abs(v) >= threshold {
            first = i
            break
        }
        let span = max(2, Int(0.0005 * sampleRate))
        var best = first
        var bestValue = abs(samples[first])
        let end = min(samples.count - 1, first + span)
        if first < end {
            for i in first...end where abs(samples[i]) > bestValue {
                best = i
                bestValue = abs(samples[i])
            }
        }
        return best
    }
}
