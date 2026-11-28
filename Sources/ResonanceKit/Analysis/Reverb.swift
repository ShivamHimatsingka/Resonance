import Foundation

public struct DecayMetrics: Equatable {
    public var edt: Double?
    public var t20: Double?
    public var t30: Double?
    /// Peak-to-noise ratio of the decay curve in dB (35 dB is needed for a trustworthy T20).
    public var dynamicRangeDB: Double
    public var c50: Double?
    public var c80: Double?
    /// Schroeder energy-decay curve in dB (0 at the direct sound), decimated to `edcStep` seconds.
    public var edcDB: [Double] = []
    public var edcStep: Double = 0.002

    public static let empty = DecayMetrics(edt: nil, t20: nil, t30: nil, dynamicRangeDB: 0, c50: nil, c80: nil)

    public var reliable: Bool { t20 != nil && dynamicRangeDB >= 35 }
    /// Best available RT60 estimate (T30, then T20, then EDT).
    public var rt60: Double? { t30 ?? t20 ?? edt }
}

public struct BandDecay: Equatable, Identifiable {
    public var id: Double { center }
    public var center: Double
    public var metrics: DecayMetrics
}

public struct ReverbResult: Equatable {
    public var broadband: DecayMetrics
    public var bands: [BandDecay]
    /// Mean RT60 across the reliable 500 Hz – 2 kHz bands (nil if none are reliable).
    public var midBandRT60: Double? {
        let v = bands.filter { [500, 1000, 2000].contains($0.center) && $0.metrics.reliable }.compactMap { $0.metrics.rt60 }
        return v.isEmpty ? nil : v.reduce(0, +) / Double(v.count)
    }
}

public enum ReverbAnalyzer {
    public static func analyze(ir: ImpulseResponse) -> ReverbResult {
        let fs = ir.sampleRate
        let pre = Int(0.005 * fs)
        let start = max(0, ir.directIndex - pre)
        let seg = Array(ir.samples[start...])
        guard seg.count > Int(0.3 * fs) else { return ReverbResult(broadband: .empty, bands: []) }
        let spec = BandSpectrum(samples: seg, sampleRate: fs)
        let offset = ir.directIndex - start
        let broad = spec.filtered(low: 100, high: min(12000, fs * 0.4))
        let broadband = decay(Array(broad[offset...]), sampleRate: fs)
        var bands: [BandDecay] = []
        for c in Bands.octaveCenters {
            let (lo, hi) = Bands.octaveEdges(c)
            let x = spec.filtered(low: lo, high: hi)
            bands.append(BandDecay(center: c, metrics: decay(Array(x[offset...]), sampleRate: fs)))
        }
        return ReverbResult(broadband: broadband, bands: bands)
    }

    /// Schroeder backward integration with Lundeby-style noise-floor truncation and noise compensation.
    public static func decay(_ x: [Double], sampleRate fs: Double) -> DecayMetrics {
        let blockLen = max(1, Int(0.005 * fs))
        let blockTime = Double(blockLen) / fs
        let nb = x.count / blockLen
        guard nb >= 30 else { return .empty }
        var energy = [Double](repeating: 0, count: x.count)
        for i in 0..<x.count { energy[i] = x[i] * x[i] }
        var blockE = [Double](repeating: 0, count: nb)
        for b in 0..<nb {
            var s = 0.0
            for i in (b * blockLen)..<((b + 1) * blockLen) { s += energy[i] }
            blockE[b] = s / Double(blockLen)
        }
        let blockDB = blockE.map { Num.db(power: $0) }
        let smoothDB = Num.movingAverage(blockDB, halfWidth: 1)
        var peak = 0
        for b in 0..<min(nb, 60) where blockDB[b] > blockDB[peak] { peak = b }

        let tailCount = max(10, nb / 10)
        var noiseE = max(blockE[(nb - tailCount)..<nb].reduce(0, +) / Double(tailCount), 1e-30)
        var truncBlock = nb
        for _ in 0..<6 {
            let noiseDB = Num.db(power: noiseE)
            var endB = nb - 1
            for k in peak..<nb where smoothDB[k] < noiseDB + 8 {
                endB = k
                break
            }
            guard endB - peak >= 4 else { truncBlock = max(endB, peak + 4); break }
            let xs = (peak...endB).map { Double($0) * blockTime }
            let ys = (peak...endB).map { blockDB[$0] }
            guard let fit = Num.linearRegression(x: xs, y: ys), fit.slope < -1 else { truncBlock = nb; break }
            let crossing = (noiseDB - fit.intercept) / fit.slope
            truncBlock = min(nb, max(peak + 5, Int(crossing / blockTime)))
            let tailStart = min(nb - 5, truncBlock + max(2, Int(0.05 / blockTime)))
            guard tailStart < nb - 4 else { break }
            let newNoise = max(blockE[tailStart..<nb].reduce(0, +) / Double(nb - tailStart), 1e-30)
            let delta = abs(Num.db(power: newNoise) - noiseDB)
            noiseE = newNoise
            if delta < 0.5 { break }
        }

        let total = min(x.count, truncBlock * blockLen)
        guard total > blockLen * 8 else { return .empty }
        var corrected = [Double](repeating: 0, count: total)
        for i in 0..<total { corrected[i] = max(energy[i] - noiseE, 0) }
        var edc = [Double](repeating: 0, count: total)
        var run = 0.0
        for i in stride(from: total - 1, through: 0, by: -1) {
            run += corrected[i]
            edc[i] = run
        }
        guard edc[0] > 0 else { return .empty }
        let edcDB = edc.map { Num.db(power: $0 / edc[0]) }

        func time(from hi: Double, to lo: Double, scale: Double) -> Double? {
            guard let a = edcDB.firstIndex(where: { $0 <= hi }),
                  let b = edcDB.firstIndex(where: { $0 <= lo }), b - a >= 8 else { return nil }
            let step = max(1, (b - a) / 400)
            let idx = Array(stride(from: a, through: b, by: step))
            let xs = idx.map { Double($0) / fs }
            let ys = idx.map { edcDB[$0] }
            guard let fit = Num.linearRegression(x: xs, y: ys), fit.slope < 0 else { return nil }
            return scale / -fit.slope
        }
        let edt = time(from: 0, to: -10, scale: 60)
        let t20 = time(from: -5, to: -25, scale: 60)
        let t30 = time(from: -5, to: -35, scale: 60)
        let dr = blockDB[peak] - Num.db(power: noiseE)

        func clarity(_ ms: Double) -> Double? {
            let split = Int(ms / 1000 * fs)
            guard split < total - 1 else { return nil }
            let early = corrected[0..<split].reduce(0, +)
            let late = corrected[split..<total].reduce(0, +)
            guard early > 0, late > 0 else { return nil }
            return 10 * log10(early / late)
        }
        let edcStride = max(1, Int(0.002 * fs))
        let edcSmall = Swift.stride(from: 0, to: total, by: edcStride).map { max(edcDB[$0], -90) }
        return DecayMetrics(edt: edt, t20: t20, t30: dr >= 45 ? t30 : nil, dynamicRangeDB: dr, c50: clarity(50), c80: clarity(80),
                            edcDB: edcSmall, edcStep: Double(edcStride) / fs)
    }
}
