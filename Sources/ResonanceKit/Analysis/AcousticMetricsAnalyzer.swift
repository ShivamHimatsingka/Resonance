import Foundation

public enum Confidence: String, Comparable {
    case low = "Low", medium = "Medium", high = "High"
    private var rank: Int { self == .low ? 0 : (self == .medium ? 1 : 2) }
    public static func < (a: Confidence, b: Confidence) -> Bool { a.rank < b.rank }
}

/// Where a physical fix would go in the room sandbox.
public enum PlacementHint: Equatable {
    case cornerBassTraps
    case sideWallFirstReflections
    case frontWallBehindSpeakers
    case parallelWallsBroadband
}

public enum RecommendationKind: Equatable {
    case mode, reflection, flutter, reverb, clarity, measurement
}

public struct Recommendation: Identifiable, Equatable {
    public var id = UUID()
    public var kind: RecommendationKind
    public var title: String
    public var detail: String
    /// Higher = more audible acoustic impact (used for ranking).
    public var impact: Double
    public var confidence: Confidence
    public var placement: PlacementHint?
}

public struct HealthComponent: Equatable, Identifiable {
    public var id: String { name }
    public var name: String
    public var penalty: Double
    public var maxPenalty: Double
    public var explanation: String
}

public struct HealthScore: Equatable {
    public var score: Int
    public var components: [HealthComponent]
    /// True when bass data was unreliable (e.g. laptop speakers): the score is capped and flagged.
    public var partial = false

    public var grade: String {
        if partial { return "Partial data" }
        switch score {
        case 85...: return "Excellent"
        case 70..<85: return "Good"
        case 50..<70: return "Fair"
        default: return "Needs work"
        }
    }
}

public struct AnalysisResult {
    public var response: FrequencyResponse
    public var smoothedThird: FrequencyResponse
    public var baseline: [Double]
    public var modes: [DetectedMode]
    public var reverb: ReverbResult
    public var reflections: ReflectionResult
    public var health: HealthScore
    public var recommendations: [Recommendation]
    public var averagedBandSNR: [BandSNR]
    public var positionsUsed: Int
    /// Lowest frequency (Hz) above which every 1/3-octave band up to 500 Hz has ≥ 20 dB SNR.
    public var reliableFromHz: Double
    public var linearityFlagged: Bool
    public var room: RoomDimensions
}

public enum AcousticMetricsAnalyzer {
    /// Full analysis of one or more measured positions (spectra are power-averaged).
    public static func analyze(records: [MeasurementRecord], room: RoomDimensions) -> AnalysisResult? {
        guard let first = records.first else { return nil }
        var power = [Double](repeating: 0, count: FrequencyGrid.count)
        for r in records {
            for i in 0..<power.count { power[i] += r.rawPower[i] / Double(records.count) }
        }
        let response = FrequencyResponse.fromPower(power)

        // Band SNR: worst case across positions, so a single noisy position cannot hide behind the others.
        var snr: [BandSNR] = []
        for (k, c) in Bands.thirdOctaveCenters.enumerated() {
            let values = records.compactMap { $0.bandSNR.count > k ? $0.bandSNR[k].snrDB : nil }
            if let v = values.min() { snr.append(BandSNR(centerFrequency: c, snrDB: v)) }
        }

        let smooth24 = response.smoothed(fraction: 24)
        let baseline = BaselineEstimator.baseline(for: smooth24.db)
        let modes = ModeDetector.detect(response: response, baseline: baseline, bandSNRs: snr, room: room)

        // Time-domain metrics from the first position (positions share the same room; averaging IRs
        // across positions would smear early reflections).
        let reverb = ReverbAnalyzer.analyze(ir: first.ir)
        let reflections = ReflectionAnalyzer.analyze(ir: first.ir)

        var reliableFrom = 500.0
        for c in Bands.thirdOctaveCenters.reversed() where c <= 500 {
            if let s = snr.first(where: { $0.centerFrequency == c })?.snrDB, s >= ModeDetector.minSNRForReliability {
                reliableFrom = c
            } else { break }
        }
        let flagged = records.contains { $0.linearity?.flagged == true }
        var health = healthScore(modes: modes, reverb: reverb, reflections: reflections)
        if reliableFrom > 63 {
            health.partial = true
            health.score = min(health.score, 79)
            if let i = health.components.firstIndex(where: { $0.name == "Bass modes" }) {
                health.components[i].explanation = String(format: "Bass below %.0f Hz could not be measured (speakers/noise).", reliableFrom)
            }
        }
        let recs = recommendations(modes: modes, reverb: reverb, reflections: reflections, room: room, reliableFrom: reliableFrom)
        return AnalysisResult(response: response, smoothedThird: response.smoothed(fraction: 3), baseline: baseline, modes: modes,
                              reverb: reverb, reflections: reflections, health: health, recommendations: recs,
                              averagedBandSNR: snr, positionsUsed: records.count, reliableFromHz: reliableFrom,
                              linearityFlagged: flagged, room: room)
    }

    static func healthScore(modes: [DetectedMode], reverb: ReverbResult, reflections: ReflectionResult) -> HealthScore {
        var comps: [HealthComponent] = []
        // Modal: sum of excess prominence over 4.5 dB of reliable modes.
        let excess = modes.filter { $0.reliable }.reduce(0.0) { $0 + max($1.prominenceDB - 3, 0) }
        let modal = min(40, excess * 1.6)
        comps.append(HealthComponent(name: "Bass modes", penalty: modal, maxPenalty: 40,
                                     explanation: modes.isEmpty ? "No strong narrowband resonances found." : "\(modes.count) resonance(s), total excess \(String(format: "%.1f", excess)) dB."))
        // RT60 target for domestic rooms/studios: 0.25–0.5 s in the mid band.
        var rtPenalty = 0.0
        var rtText = "Reverberation could not be measured reliably (noise too high)."
        if let rt = reverb.midBandRT60 {
            if rt > 0.5 { rtPenalty = min(25, (rt - 0.5) * 40) }
            else if rt < 0.2 { rtPenalty = min(10, (0.2 - rt) * 50) }
            rtText = String(format: "Mid-band RT60 %.2f s (target 0.25–0.5 s).", rt)
        }
        comps.append(HealthComponent(name: "Reverberation", penalty: rtPenalty, maxPenalty: 25, explanation: rtText))
        let flutter = reflections.flutter.map { min(15, 6 + $0.strength * 14) } ?? 0
        comps.append(HealthComponent(name: "Flutter echo", penalty: flutter, maxPenalty: 15,
                                     explanation: reflections.flutter.map { String(format: "Periodic echo every %.1f ms.", $0.periodMS) } ?? "No flutter echo detected."))
        let strong = reflections.reflections.filter { $0.levelDB > -10 && $0.delayMS < 15 }
        let early = min(10, Double(strong.count) * 4)
        comps.append(HealthComponent(name: "Early reflections", penalty: early, maxPenalty: 10,
                                     explanation: strong.isEmpty ? "No strong early reflections." : "\(strong.count) strong reflection(s) within 15 ms."))
        var clarityPenalty = 0.0
        var clarityText = "Clarity unavailable."
        if let c50 = reverb.bands.first(where: { $0.center == 1000 })?.metrics.c50 ?? reverb.broadband.c50 {
            clarityPenalty = c50 < 0 ? min(10, -c50) : 0
            clarityText = String(format: "C50 %.1f dB (speech clarity).", c50)
        }
        comps.append(HealthComponent(name: "Clarity", penalty: clarityPenalty, maxPenalty: 10, explanation: clarityText))
        let total = comps.reduce(0) { $0 + $1.penalty }
        return HealthScore(score: Int(max(0, min(100, (100 - total).rounded()))), components: comps)
    }

    static func recommendations(modes: [DetectedMode], reverb: ReverbResult, reflections: ReflectionResult, room: RoomDimensions, reliableFrom: Double) -> [Recommendation] {
        var out: [Recommendation] = []
        for (i, m) in modes.prefix(6).enumerated() {
            let conf: Confidence = !m.reliable ? .low : (m.matched != nil ? .high : .medium)
            out.append(Recommendation(
                kind: .mode,
                title: String(format: "%.0f Hz bass mode (+%.1f dB)", m.frequency, m.prominenceDB),
                detail: "\(m.dimensionHint). Q ≈ \(String(format: "%.1f", m.q)). Apply the matching Auto-PEQ cut, or place a bass trap in the nearest corner (thick porous absorbers are needed at this frequency).",
                impact: m.prominenceDB * (m.reliable ? 1.0 : 0.3) * (1 - Double(i) * 0.05),
                confidence: conf, placement: .cornerBassTraps))
        }
        if let f = reflections.flutter {
            out.append(Recommendation(
                kind: .flutter,
                title: String(format: "Flutter echo at %.1f ms (%.1f m spacing)", f.periodMS, f.separation),
                detail: "A repeating echo bounces between two parallel hard surfaces about \(String(format: "%.1f", f.separation)) m apart. Add absorption or diffusion on one of the two walls (side walls first).",
                impact: 6 + f.strength * 12, confidence: f.strength > 0.6 ? .high : .medium, placement: .parallelWallsBroadband))
        }
        for r in reflections.reflections.filter({ $0.levelDB > -9 }).prefix(3) {
            out.append(Recommendation(
                kind: .reflection,
                title: String(format: "Strong reflection at %.1f ms (%.1f dB)", r.delayMS, r.levelDB),
                detail: String(format: "The reflected path is %.1f m longer than the direct sound (surface ≈ %.1f m away if speaker and mic are close together). Treat the first-reflection point on the nearest wall with a broadband absorber.", r.pathDifference, r.colocatedSurfaceDistance),
                impact: 5 + (r.levelDB + 9) * 0.5, confidence: .medium, placement: .sideWallFirstReflections))
        }
        if let rt = reverb.midBandRT60 {
            if rt > 0.55 {
                out.append(Recommendation(kind: .reverb, title: String(format: "Room is lively: RT60 %.2f s", rt),
                                          detail: "Add broadband absorption (rugs, curtains, 5–10 cm panels on side walls and ceiling) to bring mid-band RT60 under about 0.5 s.",
                                          impact: (rt - 0.5) * 30, confidence: reverb.bands.first(where: { $0.center == 1000 })?.metrics.reliable == true ? .high : .medium,
                                          placement: .frontWallBehindSpeakers))
            } else if rt < 0.18 {
                out.append(Recommendation(kind: .reverb, title: String(format: "Room is very dry: RT60 %.2f s", rt),
                                          detail: "The room is heavily damped; consider adding diffusion or removing some absorption for a more natural sound.",
                                          impact: 3, confidence: .medium, placement: nil))
            }
        }
        if reliableFrom > 80 {
            out.append(Recommendation(kind: .measurement, title: String(format: "Bass data only reliable above ~%.0f Hz", reliableFrom),
                                      detail: "Your speakers or the noise floor did not deliver enough low-frequency energy for a trustworthy measurement below this. Raise the output level, use a speaker with more bass output, or measure in a quieter moment. Modes below this frequency are not shown as reliable.",
                                      impact: 4, confidence: .high, placement: nil))
        }
        return out.sorted { $0.impact > $1.impact }
    }
}
