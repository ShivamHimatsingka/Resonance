import Foundation

/// Log-spaced analysis grid, 48 points per octave from 20 Hz to ~20 kHz.
public enum FrequencyGrid {
    public static let pointsPerOctave = 48
    public static let minFrequency = 20.0
    public static let frequencies: [Double] = (0...478).map { 20 * pow(2, Double($0) / 48) }
    public static var count: Int { frequencies.count }

    public static func index(nearest frequency: Double) -> Int {
        let i = Int((Double(pointsPerOctave) * log2(max(frequency, minFrequency) / minFrequency)).rounded())
        return min(max(i, 0), count - 1)
    }
}

/// Magnitude response in dB on the log grid. Levels are *relative*: the mic is uncalibrated, so the
/// curve is normalised to its mean level between 100 Hz and 1 kHz.
public struct FrequencyResponse: Equatable {
    public var frequencies: [Double]
    public var db: [Double]

    public init(frequencies: [Double] = FrequencyGrid.frequencies, db: [Double]) {
        self.frequencies = frequencies
        self.db = db
    }

    /// Builds a normalised response from linear power on the standard grid.
    public static func fromPower(_ power: [Double]) -> FrequencyResponse {
        var db = power.map { Num.db(power: $0) }
        let lo = FrequencyGrid.index(nearest: 100), hi = FrequencyGrid.index(nearest: 1000)
        let ref = db[lo...hi].reduce(0, +) / Double(hi - lo + 1)
        for i in 0..<db.count { db[i] -= ref }
        return FrequencyResponse(db: db)
    }

    /// Fractional-octave smoothing (power average). `fraction` = N for 1/N octave.
    public func smoothed(fraction: Int) -> FrequencyResponse {
        let half = max(1, Int((Double(FrequencyGrid.pointsPerOctave) / (2.0 * Double(fraction))).rounded()))
        let power = db.map { pow(10, $0 / 10) }
        let avg = Num.movingAverage(power, halfWidth: half)
        return FrequencyResponse(frequencies: frequencies, db: avg.map { Num.db(power: $0) })
    }

    public func value(at frequency: Double) -> Double { db[FrequencyGrid.index(nearest: frequency)] }

    public func adding(_ curve: [Double]) -> FrequencyResponse {
        FrequencyResponse(frequencies: frequencies, db: zip(db, curve).map { $0 + $1 })
    }
}

public enum BaselineEstimator {
    /// Robust local baseline: 1-octave rolling median (ignores narrow peaks) smoothed over 1/4 octave.
    /// Peaks are measured as deviation from this curve, which cancels slow mic and speaker coloration.
    public static func baseline(for db: [Double]) -> [Double] {
        let median = Num.rollingMedian(db, halfWidth: FrequencyGrid.pointsPerOctave / 2)
        return Num.movingAverage(median, halfWidth: FrequencyGrid.pointsPerOctave / 8)
    }
}

public enum ResponseAnalyzer {
    /// Linear power spectrum of the impulse response on the standard grid.
    public static func power(of ir: ImpulseResponse, windowSeconds: Double = 0.6) -> [Double] {
        let fs = ir.sampleRate
        let pre = Int(0.002 * fs)
        let start = max(0, ir.directIndex - pre)
        let length = min(ir.samples.count - start, Int(windowSeconds * fs) + pre)
        guard length > 64 else { return [Double](repeating: 1e-30, count: FrequencyGrid.count) }
        var seg = Array(ir.samples[start..<(start + length)])
        // Fade in over 1 ms, taper the last 40 % with a half-Hann to avoid truncation ripple.
        let fadeIn = max(1, Int(0.001 * fs))
        for i in 0..<min(fadeIn, length) { seg[i] *= 0.5 * (1 - cos(Double.pi * Double(i) / Double(fadeIn))) }
        let taperStart = Int(Double(length) * 0.6)
        for i in taperStart..<length {
            let t = Double(i - taperStart) / Double(max(1, length - taperStart))
            seg[i] *= 0.5 * (1 + cos(Double.pi * t))
        }
        let size = DSPMath.nextPowerOfTwo(max(1 << 16, length * 4))
        let (re, im) = FFT.shared(size: size).forward(seg)
        let half = size / 2
        var bins = [Double](repeating: 0, count: half + 1)
        for k in 0...half { bins[k] = re[k] * re[k] + im[k] * im[k] }
        return mapToGrid(bins: bins, binHz: fs / Double(size))
    }

    /// Maps linear-frequency power bins onto the log grid: average within ±1/96 octave, or interpolate
    /// when the window holds no bin (low frequencies).
    static func mapToGrid(bins: [Double], binHz: Double) -> [Double] {
        let half = pow(2.0, 1.0 / 96.0)
        return FrequencyGrid.frequencies.map { f in
            let lo = Int((f / half / binHz).rounded(.up))
            let hi = Int((f * half / binHz).rounded(.down))
            if hi >= lo, hi < bins.count {
                var s = 0.0
                for k in lo...hi { s += bins[k] }
                return max(s / Double(hi - lo + 1), 1e-30)
            }
            let pos = f / binHz
            let k0 = min(max(Int(pos.rounded(.down)), 0), bins.count - 2)
            let frac = min(max(pos - Double(k0), 0), 1)
            return max(bins[k0] * (1 - frac) + bins[k0 + 1] * frac, 1e-30)
        }
    }
}
