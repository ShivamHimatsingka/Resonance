import Foundation

public struct EarlyReflection: Identifiable, Equatable {
    public var id = UUID()
    public var delayMS: Double
    /// Level relative to the direct sound in dB.
    public var levelDB: Double
    /// Extra path travelled compared with the direct sound: Δt · c.
    public var pathDifference: Double
    /// Distance to the reflecting surface *if* speaker and mic are co-located: Δt · c / 2.
    public var colocatedSurfaceDistance: Double { pathDifference / 2 }
}

public struct FlutterEcho: Equatable {
    public var periodMS: Double
    /// Spacing between the parallel surfaces: s = τ · c / 2.
    public var separation: Double
    /// Normalised autocorrelation of the detrended envelope (0...1).
    public var strength: Double
}

public struct ReflectionResult: Equatable {
    public var reflections: [EarlyReflection]
    public var flutter: FlutterEcho?
}

public enum ReflectionAnalyzer {
    public static func analyze(ir: ImpulseResponse) -> ReflectionResult {
        let fs = ir.sampleRate
        let pre = Int(0.002 * fs)
        let start = max(0, ir.directIndex - pre)
        let length = min(ir.samples.count - start, Int(0.2 * fs))
        guard length > Int(0.09 * fs) else { return ReflectionResult(reflections: [], flutter: nil) }
        let seg = Array(ir.samples[start..<(start + length)])
        // Early reflections are visible at high frequencies; low frequencies are dominated by modal ringing.
        let hp = BandSpectrum(samples: seg, sampleRate: fs).filtered(low: 700, high: min(8000, fs * 0.4))

        // Envelope on a 0.25 ms grid: peak |x| per step, lightly smoothed.
        let step = max(1, Int(0.00025 * fs))
        let stepTime = Double(step) / fs
        let count = hp.count / step
        var env = [Double](repeating: 0, count: count)
        for i in 0..<count {
            var m = 0.0
            for j in (i * step)..<min(hp.count, (i + 1) * step) { m = max(m, abs(hp[j])) }
            env[i] = m
        }
        env = Num.movingAverage(env, halfWidth: 1)
        let directEnv = env[0..<min(count, Int(0.004 / stepTime) + 1)].max() ?? 1
        guard directEnv > 0 else { return ReflectionResult(reflections: [], flutter: nil) }

        // Reflections 3–80 ms after the direct sound.
        let directPos = pre / step
        let from = directPos + Int(0.003 / stepTime)
        let to = min(count - 1, directPos + Int(0.08 / stepTime))
        var reflections: [EarlyReflection] = []
        if to > from + 4 {
            let win = Int(0.004 / stepTime)
            for i in (from + 1)..<to where env[i] >= env[i - 1] && env[i] > env[i + 1] {
                let local = Num.median(Array(env[max(0, i - win)...min(count - 1, i + win)]))
                let rel = Num.db(amplitude: env[i] / directEnv)
                if env[i] >= 2.5 * local && rel >= -30 {
                    let delay = Double(i - directPos) * stepTime
                    reflections.append(EarlyReflection(delayMS: delay * 1000, levelDB: rel, pathDifference: delay * Acoustics.speedOfSound))
                }
            }
        }
        // Keep the strongest 8, at least 0.7 ms apart.
        var kept: [EarlyReflection] = []
        for r in reflections.sorted(by: { $0.levelDB > $1.levelDB }) where !kept.contains(where: { abs($0.delayMS - r.delayMS) < 0.7 }) {
            kept.append(r)
            if kept.count == 8 { break }
        }
        kept.sort { $0.delayMS < $1.delayMS }
        return ReflectionResult(reflections: kept, flutter: flutter(env: env, directPos: directPos, stepTime: stepTime))
    }

    /// Flutter echo = periodic spike train: strong autocorrelation of the detrended log-envelope.
    static func flutter(env: [Double], directPos: Int, stepTime: Double) -> FlutterEcho? {
        let from = directPos + Int(0.005 / stepTime)
        let to = min(env.count, directPos + Int(0.15 / stepTime))
        guard to - from > Int(0.08 / stepTime) else { return nil }
        let logEnv = env[from..<to].map { 20 * log10(max($0, 1e-12)) }
        let trend = Num.movingAverage(Array(logEnv), halfWidth: Int(0.01 / stepTime))
        var d = zip(logEnv, trend).map { $0 - $1 }
        let mean = d.reduce(0, +) / Double(d.count)
        d = d.map { $0 - mean }
        let energy = d.reduce(0) { $0 + $1 * $1 }
        guard energy > 1e-9 else { return nil }
        func autocorr(_ lag: Int) -> Double {
            guard lag < d.count else { return 0 }
            var s = 0.0
            for i in 0..<(d.count - lag) { s += d[i] * d[i + lag] }
            return s / energy
        }
        let minLag = Int(0.005 / stepTime), maxLag = Int(0.06 / stepTime)
        var bestLag = 0, best = 0.0
        for lag in minLag...maxLag {
            let r = autocorr(lag)
            if r > best { best = r; bestLag = lag }
        }
        guard bestLag > 0, best >= 0.4 else { return nil }
        let second = autocorr(bestLag * 2)
        guard bestLag * 2 >= d.count || second >= 0.2 else { return nil }
        let period = Double(bestLag) * stepTime
        return FlutterEcho(periodMS: period * 1000, separation: period * Acoustics.speedOfSound / 2, strength: min(best, 1))
    }
}
