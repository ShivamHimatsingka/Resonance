import Foundation

public struct SelfTestResult {
    public var roomName: String
    public var modesFound: Int
    public var modesMatched: Int
    public var meanFrequencyErrorHz: Double
    public var rt60Measured: Double
    public var rt60Truth: Double
    public var rt60ErrorPercent: Double
    public var eqImprovementPercent: Double
    public var eqPredictionErrorDB: Double

    public var passed: Bool {
        modesMatched >= max(2, modesFound / 2) && meanFrequencyErrorHz < 3 && rt60ErrorPercent < 20 && eqImprovementPercent > 15
    }
}

/// Runs the whole measurement → analysis → EQ → verification chain on a virtual room whose true
/// properties are known exactly, and reports how closely the app recovers them.
public enum AccuracySelfTest {
    public static func run(room: VirtualRoom = .smallBedroom) -> SelfTestResult? {
        let fs = 48000.0
        func measure(eq: [PEQFilter], seed: UInt64) -> MeasurementRecord {
            let sweep = SweepGenerator.make(SweepConfiguration(duration: 5, sampleRate: fs))
            var playback = sweep.playbackSignal(leadIn: 0.5, tail: 3.5)
            if !eq.isEmpty { playback = BiquadCascade(filters: eq, sampleRate: fs).process(playback) }
            let rec = room.recording(playback: playback, sampleRate: fs, seed: seed)
            return MeasurementProcessor.process(recording: rec, sweep: sweep, label: "self-test", source: "virtual", eqApplied: !eq.isEmpty)
        }
        let before = measure(eq: [], seed: 7)
        guard let analysis = AcousticMetricsAnalyzer.analyze(records: [before], room: room.dimensions) else { return nil }
        let predicted = RoomModeCalculator.predictedModes(room: room.dimensions, maxFrequency: 400)
        var matched = 0
        var errors: [Double] = []
        for m in analysis.modes {
            if let p = RoomModeCalculator.match(frequency: m.frequency, in: predicted) { matched += 1; errors.append(abs(p.frequency - m.frequency)) }
        }
        let seconds = min(1.3, max(0.5, room.sabineRT60 * 1.4 + 0.1))
        let truth = ReverbAnalyzer.analyze(ir: ImpulseResponse(samples: room.impulseResponse(sampleRate: fs, seconds: seconds, deviceColoration: false), sampleRate: fs))
        guard let measuredRT = analysis.reverb.midBandRT60, let truthRT = truth.midBandRT60 else { return nil }
        let solution = AutoPEQSolver.solve(response: analysis.response, baseline: analysis.baseline, bandSNRs: analysis.averagedBandSNR)
        let after = measure(eq: solution.filters, seed: 8)
        let v = Verifier.verify(before: before, after: after, solution: solution, modes: analysis.modes)
        return SelfTestResult(roomName: room.name, modesFound: analysis.modes.count, modesMatched: matched,
                              meanFrequencyErrorHz: errors.isEmpty ? 99 : errors.reduce(0, +) / Double(errors.count),
                              rt60Measured: measuredRT, rt60Truth: truthRT, rt60ErrorPercent: abs(measuredRT - truthRT) / truthRT * 100,
                              eqImprovementPercent: v.improvementPercent, eqPredictionErrorDB: v.predictionErrorRMS)
    }
}
