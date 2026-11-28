import Foundation

public struct PEQSettings: Equatable {
    public var maxFilters = 8
    public var maxCutDB = 12.0
    public var qRange = 2.0...12.0
    public var frequencyRange = 40.0...500.0
    /// Residual (dB above baseline) below which no further filters are added.
    public var minimumResidualDB = 3.0
    /// Deviations smaller than this are treated as ripple and left alone.
    public var toleranceDB = 1.0
    public var sampleRate = 48000.0
    public init() {}
}

public struct PEQSolution {
    public var filters: [PEQFilter]
    public var settings: PEQSettings
    /// Sum of all filter magnitudes on the standard grid (dB, ≤ 0).
    public var correctionCurve: [Double]
    public var rmsBefore: Double
    public var rmsAfter: Double

    public func predicted(from response: FrequencyResponse) -> FrequencyResponse { response.adding(correctionCurve) }
}

/// Narrowband "mode tamer": greedy placement of cut-only peaking filters followed by coordinate
/// descent on (frequency, Q, gain). Only narrow deviations above the response's own baseline are
/// targeted, so slow mic/speaker coloration never influences the result and nothing is ever boosted.
public enum AutoPEQSolver {
    public static func solve(response: FrequencyResponse, baseline: [Double], bandSNRs: [BandSNR],
                             settings: PEQSettings = PEQSettings()) -> PEQSolution {
        let freqs = response.frequencies
        let smooth = response.smoothed(fraction: 24).db
        let deviation = zip(smooth, baseline).map { $0 - $1 }
        let lo = FrequencyGrid.index(nearest: settings.frequencyRange.lowerBound)
        let hi = FrequencyGrid.index(nearest: settings.frequencyRange.upperBound)
        // Only points whose band SNR is trustworthy participate (unknown SNR => allow, e.g. imported data).
        let usable: [Bool] = (0..<freqs.count).map { i in
            guard i >= lo && i <= hi else { return false }
            guard let snr = BandSNRAnalyzer.snr(at: freqs[i], in: bandSNRs) else { return true }
            return snr >= ModeDetector.minSNRForReliability
        }
        let target = deviation.map { max($0 - settings.toleranceDB, 0) }
        let idx = Array(lo...hi)

        // Work on the in-band grid points only; filter responses are cached per candidate.
        let fvals = idx.map { freqs[$0] }
        let tgt = idx.map { target[$0] }
        let use = idx.map { usable[$0] }
        func filterCurve(_ f: PEQFilter) -> [Double] {
            let c = f.coefficients(sampleRate: settings.sampleRate)
            return fvals.map { c.magnitudeDB(at: $0, sampleRate: settings.sampleRate) }
        }
        func cost(totalH: [Double]) -> Double {
            var total = 0.0
            for i in 0..<fvals.count where use[i] {
                let r = tgt[i] + totalH[i]
                total += r > 0 ? r * r : 0.5 * r * r
            }
            return total
        }
        func cost(_ filters: [PEQFilter]) -> Double {
            var h = [Double](repeating: 0, count: fvals.count)
            for f in filters where f.enabled {
                let r = filterCurve(f)
                for i in 0..<h.count { h[i] += r[i] }
            }
            return cost(totalH: h)
        }

        func residuals(_ filters: [PEQFilter]) -> [Double] {
            (0..<freqs.count).map { i in
                guard usable[i] else { return 0 }
                var h = 0.0
                for f in filters { h += peakingDB(f, at: freqs[i], fs: settings.sampleRate) }
                return target[i] + h
            }
        }

        func clamp(_ f: PEQFilter) -> PEQFilter {
            var g = f
            g.frequency = min(max(g.frequency, settings.frequencyRange.lowerBound), settings.frequencyRange.upperBound)
            g.q = min(max(g.q, settings.qRange.lowerBound), settings.qRange.upperBound)
            g.gainDB = min(max(g.gainDB, -settings.maxCutDB), 0)
            return g
        }

        /// Pattern search on one filter within the set (other filters' responses are fixed and cached).
        func refine(_ filters: inout [PEQFilter], index k: Int, iterations: Int = 40) {
            var others = [Double](repeating: 0, count: fvals.count)
            for (j, f) in filters.enumerated() where j != k && f.enabled {
                let r = filterCurve(f)
                for i in 0..<others.count { others[i] += r[i] }
            }
            func trialCost(_ f: PEQFilter) -> Double {
                let r = filterCurve(f)
                var h = others
                for i in 0..<h.count { h[i] += r[i] }
                return cost(totalH: h)
            }
            var best = trialCost(filters[k])
            var stepF = 1.0 / 24.0, stepG = 1.5, stepQ = 0.2
            for _ in 0..<iterations {
                var improved = false
                let original = filters[k]
                var trials: [PEQFilter] = []
                var t = original; t.frequency *= pow(2, stepF); trials.append(t)
                t = original; t.frequency *= pow(2, -stepF); trials.append(t)
                t = original; t.gainDB += stepG; trials.append(t)
                t = original; t.gainDB -= stepG; trials.append(t)
                t = original; t.q *= 1 + stepQ; trials.append(t)
                t = original; t.q /= 1 + stepQ; trials.append(t)
                for trial in trials {
                    let candidate = clamp(trial)
                    let c = trialCost(candidate)
                    if c < best - 1e-9 {
                        best = c
                        filters[k] = candidate
                        improved = true
                    }
                }
                if !improved {
                    stepF /= 2; stepG /= 2; stepQ /= 2
                    if stepG < 0.05 { break }
                }
            }
        }

        var filters: [PEQFilter] = []
        for _ in 0..<settings.maxFilters {
            let r = residuals(filters)
            guard let peak = idx.max(by: { r[$0] < r[$1] }), r[peak] >= settings.minimumResidualDB else { break }
            // Initial Q from the half-height width of the residual peak.
            let half = r[peak] - 3
            var l = peak, u = peak
            while l > lo && r[l] > half { l -= 1 }
            while u < hi && r[u] > half { u += 1 }
            let bw = max(freqs[u] - freqs[l], freqs[peak] / 12)
            let q = min(max(freqs[peak] / bw, settings.qRange.lowerBound), settings.qRange.upperBound)
            filters.append(clamp(PEQFilter(frequency: freqs[peak], q: q, gainDB: -min(r[peak], settings.maxCutDB))))
            for k in 0..<filters.count { refine(&filters, index: k) }
        }

        filters = merge(filters, settings: settings, clamp: clamp)
        for pass in 0..<2 {
            _ = pass
            for k in 0..<filters.count { refine(&filters, index: k, iterations: 30) }
        }
        filters = filters.filter { $0.gainDB <= -1.0 }.sorted { $0.frequency < $1.frequency }

        let curve = freqs.map { f in filters.reduce(0.0) { $0 + peakingDB($1, at: f, fs: settings.sampleRate) } }
        func rms(_ extra: [Double]) -> Double {
            var s = 0.0, n = 0
            for i in idx where usable[i] {
                let r = max(deviation[i] + extra[i] - settings.toleranceDB, 0)
                s += r * r; n += 1
            }
            return n > 0 ? (s / Double(n)).squareRoot() : 0
        }
        return PEQSolution(filters: filters, settings: settings, correctionCurve: curve,
                           rmsBefore: rms([Double](repeating: 0, count: freqs.count)), rmsAfter: rms(curve))
    }

    /// Anti-fighting: cuts closer than 1/6 octave are merged so they never stack into one deep notch.
    static func merge(_ filters: [PEQFilter], settings: PEQSettings, clamp: (PEQFilter) -> PEQFilter) -> [PEQFilter] {
        var sorted = filters.sorted { $0.frequency < $1.frequency }
        var i = 0
        while i + 1 < sorted.count {
            let a = sorted[i], b = sorted[i + 1]
            if log2(b.frequency / a.frequency) < 1.0 / 6.0 {
                let wa = abs(a.gainDB), wb = abs(b.gainDB)
                let f = exp((log(a.frequency) * wa + log(b.frequency) * wb) / (wa + wb))
                let merged = clamp(PEQFilter(frequency: f, q: min(a.q, b.q), gainDB: -min(wa + wb, settings.maxCutDB) * 0.85))
                sorted.replaceSubrange(i...(i + 1), with: [merged])
            } else {
                i += 1
            }
        }
        return sorted
    }

    static func peakingDB(_ f: PEQFilter, at frequency: Double, fs: Double) -> Double {
        guard f.enabled else { return 0 }
        return f.coefficients(sampleRate: fs).magnitudeDB(at: frequency, sampleRate: fs)
    }
}

public enum PEQExport {
    private static func f(_ v: Double, _ digits: Int = 1) -> String { String(format: "%.\(digits)f", v) }

    /// REW / EqualizerAPO style text.
    public static func equalizerAPO(_ filters: [PEQFilter], preampDB: Double = 0) -> String {
        var lines = ["# Resonance Auto-PEQ (cut-only mode tamer)", "Preamp: \(f(preampDB)) dB"]
        for (i, x) in filters.enumerated() where x.enabled {
            lines.append("Filter \(i + 1): ON PK Fc \(f(x.frequency)) Hz Gain \(f(x.gainDB)) dB Q \(f(x.q, 2))")
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// CamillaDSP YAML (filters + pipeline snippet).
    public static func camillaDSP(_ filters: [PEQFilter]) -> String {
        let active = filters.filter { $0.enabled }
        var out = "# Resonance Auto-PEQ for CamillaDSP\nfilters:\n"
        for (i, x) in active.enumerated() {
            out += "  resonance_\(i + 1):\n    type: Biquad\n    parameters:\n      type: Peaking\n      freq: \(f(x.frequency))\n      q: \(f(x.q, 2))\n      gain: \(f(x.gainDB))\n"
        }
        out += "pipeline:\n  - type: Filter\n    channels: [0, 1]\n    names:\n"
        for i in 0..<active.count { out += "      - resonance_\(i + 1)\n" }
        return out
    }

    /// Plain CSV list.
    public static func csv(_ filters: [PEQFilter]) -> String {
        "frequency_hz,q,gain_db\n" + filters.filter { $0.enabled }.map { "\(f($0.frequency)),\(f($0.q, 2)),\(f($0.gainDB))" }.joined(separator: "\n") + "\n"
    }
}

public struct ModeVerification: Identifiable, Equatable {
    public var id = UUID()
    public var frequency: Double
    public var before: Double
    public var after: Double
    public var improvement: Double { before - after }
}

public struct VerificationResult {
    public var before: FrequencyResponse
    public var after: FrequencyResponse
    public var measuredDelta: [Double]
    public var predictedDelta: [Double]
    public var modes: [ModeVerification]
    public var rmsBefore: Double
    public var rmsAfter: Double
    /// RMS difference between measured and predicted change over 40–500 Hz.
    public var predictionErrorRMS: Double
    public var improvementPercent: Double { rmsBefore > 0.01 ? max(0, (1 - rmsAfter / rmsBefore)) * 100 : 0 }
}

public enum Verifier {
    /// Compares two measurements of the SAME position with the same mic (before and with EQ applied).
    /// The mic response cancels exactly in the difference, so this needs no calibration.
    public static func verify(before: MeasurementRecord, after: MeasurementRecord, solution: PEQSolution, modes: [DetectedMode]) -> VerificationResult {
        let rb = before.response, ra = after.response
        // Align overall level over a broad, EQ-free region (1–4 kHz) before differencing.
        let a = FrequencyGrid.index(nearest: 1000), b = FrequencyGrid.index(nearest: 4000)
        var off = 0.0
        for i in a...b { off += ra.db[i] - rb.db[i] }
        off /= Double(b - a + 1)
        let aligned = FrequencyResponse(db: ra.db.map { $0 - off })
        let delta = zip(aligned.db, rb.db).map { $0 - $1 }

        let base0 = BaselineEstimator.baseline(for: rb.smoothed(fraction: 24).db)
        let base1 = BaselineEstimator.baseline(for: aligned.smoothed(fraction: 24).db)
        let d0 = zip(rb.smoothed(fraction: 24).db, base0).map { $0 - $1 }
        let d1 = zip(aligned.smoothed(fraction: 24).db, base1).map { $0 - $1 }
        let lo = FrequencyGrid.index(nearest: 40), hi = FrequencyGrid.index(nearest: 500)

        func rms(_ d: [Double]) -> Double {
            var s = 0.0
            for i in lo...hi { let r = max(d[i] - solution.settings.toleranceDB, 0); s += r * r }
            return (s / Double(hi - lo + 1)).squareRoot()
        }
        func localMax(_ d: [Double], _ f: Double) -> Double {
            let c = FrequencyGrid.index(nearest: f)
            return d[max(0, c - 4)...min(d.count - 1, c + 4)].max() ?? 0
        }
        var err = 0.0
        for i in lo...hi { let e = delta[i] - solution.correctionCurve[i]; err += e * e }
        let mv = modes.filter { $0.reliable }.prefix(8).map {
            ModeVerification(frequency: $0.frequency, before: localMax(d0, $0.frequency), after: localMax(d1, $0.frequency))
        }
        return VerificationResult(before: rb, after: aligned, measuredDelta: delta, predictedDelta: solution.correctionCurve,
                                  modes: mv, rmsBefore: rms(d0), rmsAfter: rms(d1),
                                  predictionErrorRMS: (err / Double(hi - lo + 1)).squareRoot())
    }
}
