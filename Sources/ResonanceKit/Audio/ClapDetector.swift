import Foundation

/// Detects a sudden transient (clap, balloon pop) rising ≥ 18 dB above the ambient noise floor.
/// Feed it blocks of mono samples; it keeps a pre-roll so the whole transient is captured.
public struct ClapDetector {
    public let sampleRate: Double
    public var thresholdDB = 18.0
    private let windowLength: Int
    private var noiseFloor: Double = 0
    private var primed = 0
    private var history: [Double] = []
    private var recording = false
    private var captured: [Double] = []
    private let preRoll: Int
    private let postRoll: Int
    public private(set) var triggerLevelDB: Double = 0

    public init(sampleRate: Double, preRollSeconds: Double = 0.1, postRollSeconds: Double = 3.0) {
        self.sampleRate = sampleRate
        self.windowLength = max(8, Int(0.005 * sampleRate))
        self.preRoll = Int(preRollSeconds * sampleRate)
        self.postRoll = Int(postRollSeconds * sampleRate)
    }

    /// Returns the captured clap (pre-roll + post-roll) once complete.
    public mutating func process(_ block: [Double]) -> [Double]? {
        if recording {
            captured.append(contentsOf: block)
            if captured.count >= preRoll + postRoll {
                recording = false
                let out = captured
                captured = []
                history.removeAll()
                return out
            }
            return nil
        }
        var offset = 0
        while offset < block.count {
            let end = min(block.count, offset + windowLength)
            let window = Array(block[offset..<end])
            var peak = 0.0
            for v in window { peak = max(peak, abs(v)) }
            let level = Num.db(amplitude: peak)
            history.append(contentsOf: window)
            if history.count > preRoll + windowLength * 2 { history.removeFirst(history.count - preRoll - windowLength * 2) }
            primed += 1
            if primed < 40 {
                // Prime the noise floor over the first ~0.2 s.
                noiseFloor = noiseFloor == 0 ? level : max(noiseFloor, level)
            } else if level - noiseFloor >= thresholdDB && level > -60 {
                triggerLevelDB = level - noiseFloor
                recording = true
                captured = history
                captured.append(contentsOf: block[end...])
                return nil
            } else {
                // Slow tracking of the noise floor (never follows the transient itself).
                noiseFloor = 0.98 * noiseFloor + 0.02 * level
            }
            offset = end
        }
        return nil
    }

    public mutating func reset() {
        noiseFloor = 0; primed = 0; history.removeAll(); recording = false; captured.removeAll()
    }
}
