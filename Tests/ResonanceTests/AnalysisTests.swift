import XCTest
import simd
@testable import ResonanceKit

final class AnalysisTests: XCTestCase {
    /// Exponentially decaying Gaussian noise with a known RT60 and a noise floor.
    private func decayingNoise(rt60: Double, seconds: Double = 3, floorDB: Double = -70, fs: Double = 48000, seed: UInt64 = 1) -> [Double] {
        var rng = SplitMix64(seed: seed)
        let n = Int(seconds * fs)
        let tau = rt60 / 6.9078 // amplitude decay constant
        var x = [Double](repeating: 0, count: n)
        for i in 0..<n { x[i] = exp(-Double(i) / fs / tau) * rng.gaussian() + pow(10, floorDB / 20) * rng.gaussian() }
        return x
    }

    func testRT60AgainstAnalyticDecay() {
        for target in [0.3, 0.6, 1.0] {
            var x = decayingNoise(rt60: target)
            x[0] = 30
            let m = ReverbAnalyzer.decay(x, sampleRate: 48000)
            XCTAssertNotNil(m.t20)
            XCTAssertEqual(m.t20 ?? 0, target, accuracy: target * 0.12, "T20 for RT60 \(target)")
            XCTAssertTrue(m.reliable)
        }
    }

    func testLundebyNoiseFloorKeepsRT60Honest() {
        // Strong noise floor (-35 dB re peak) must not inflate T20 much.
        var x = decayingNoise(rt60: 0.5, floorDB: -33)
        x[0] = 30
        let m = ReverbAnalyzer.decay(x, sampleRate: 48000)
        XCTAssertEqual(m.t20 ?? 0, 0.5, accuracy: 0.1)
    }

    func testClarityOfPureExponentialDecay() {
        var x = decayingNoise(rt60: 0.5, floorDB: -90)
        x[0] = 0
        let m = ReverbAnalyzer.decay(x, sampleRate: 48000)
        // Energy decays as exp(-13.8 t / RT60): C50 = 10 log10(exp(13.8*0.05/0.5) - 1)
        let expected = 10 * log10(exp(13.8155 * 0.05 / 0.5) - 1)
        XCTAssertEqual(m.c50 ?? -99, expected, accuracy: 1.0)
    }

    func testModeDetectionOnSyntheticModalIR() {
        let fs = 48000.0
        let n = Int(2.0 * fs)
        var rng = SplitMix64(seed: 11)
        var h = [Double](repeating: 0, count: n)
        h[480] = 1.0                                         // direct sound
        for i in 480..<n { h[i] += 0.03 * exp(-Double(i - 480) / fs / 0.09) * rng.gaussian() } // diffuse tail
        let modes: [(Double, Double)] = [(57.0, 0.08), (86.0, 0.07), (128.0, 0.06)] // f, decay const
        for (f, tau) in modes {
            for i in 480..<n {
                let t = Double(i - 480) / fs
                h[i] += 0.03 * exp(-t / tau) * sin(2 * Double.pi * f * t)
            }
        }
        let ir = ImpulseResponse(samples: h, sampleRate: fs)
        let resp = FrequencyResponse.fromPower(ResponseAnalyzer.power(of: ir))
        let baseline = BaselineEstimator.baseline(for: resp.smoothed(fraction: 24).db)
        let found = ModeDetector.detect(response: resp, baseline: baseline, bandSNRs: [], room: nil)
        for (f, _) in modes {
            XCTAssertTrue(found.contains { abs($0.frequency - f) < 0.03 * f }, "mode near \(f) Hz not found in \(found.map { $0.frequency })")
        }
        for m in found where abs(m.frequency - 128) < 4 { XCTAssertGreaterThan(m.prominenceDB, 4.5) }
    }

    func testPredictedRoomModes() {
        let room = RoomDimensions(length: 5, width: 4, height: 2.5)
        let modes = RoomModeCalculator.predictedModes(room: room, maxFrequency: 200)
        XCTAssertEqual(modes.first?.frequency ?? 0, 343.0 / 10, accuracy: 0.01)
        XCTAssertEqual(modes.first?.kind, .axial)
        XCTAssertNotNil(RoomModeCalculator.match(frequency: 43, in: modes))
    }

    func testFlutterEchoDetected() {
        let fs = 48000.0
        var rng = SplitMix64(seed: 5)
        var h = [Double](repeating: 0, count: Int(0.5 * fs))
        h[240] = 1
        let period = Int(0.0142 * fs)
        var k = 1
        while 240 + k * period < h.count && k < 12 {
            // short bright burst per bounce, decaying 1.5 dB per bounce
            let amp = pow(10, -1.5 * Double(k) / 20) * 0.5
            for j in 0..<24 { h[240 + k * period + j] += amp * rng.gaussian() }
            k += 1
        }
        let r = ReflectionAnalyzer.analyze(ir: ImpulseResponse(samples: h, sampleRate: fs))
        XCTAssertNotNil(r.flutter)
        XCTAssertEqual(r.flutter?.periodMS ?? 0, 14.2, accuracy: 0.8)
        XCTAssertEqual(r.flutter?.separation ?? 0, 2.43, accuracy: 0.15)
    }

    func testEarlyReflectionDelayAndDistance() {
        let fs = 48000.0
        var rng = SplitMix64(seed: 9)
        var h = [Double](repeating: 0, count: Int(0.4 * fs))
        h[240] = 1
        for i in 0..<h.count { h[i] += 0.002 * rng.gaussian() }
        let delay = Int(0.0123 * fs)
        for j in 0..<12 { h[240 + delay + j] += 0.5 * sin(2 * Double.pi * 3000 * Double(j) / fs) }
        let r = ReflectionAnalyzer.analyze(ir: ImpulseResponse(samples: h, sampleRate: fs))
        let hit = r.reflections.first { abs($0.delayMS - 12.3) < 0.6 }
        XCTAssertNotNil(hit, "reflections: \(r.reflections.map { $0.delayMS })")
        XCTAssertEqual(hit?.pathDifference ?? 0, 0.0123 * 343, accuracy: 0.2)
    }
}

final class PipelineTests: XCTestCase {
    private func measure(room: VirtualRoom, eq: [PEQFilter] = [], fs: Double = 48000, seed: UInt64 = 7) -> (MeasurementRecord, SweepSignal) {
        let sweep = SweepGenerator.make(SweepConfiguration(duration: 5, sampleRate: fs))
        var playback = sweep.playbackSignal(leadIn: 0.5, tail: 3.5)
        if !eq.isEmpty { playback = BiquadCascade(filters: eq, sampleRate: fs).process(playback) }
        let rec = room.recording(playback: playback, sampleRate: fs, seed: seed)
        return (MeasurementProcessor.process(recording: rec, sweep: sweep, label: "t", source: "demo", eqApplied: !eq.isEmpty), sweep)
    }

    func testDemoRoomEndToEnd() throws {
        let room = VirtualRoom.smallBedroom
        let (rec, _) = measure(room: room)
        // direct sound arrives at latency + propagation
        let dist = simd_length(room.source - room.listener)
        let expected = 1850 + dist / 343 * 48000 + 0 // latency in recording, leadIn is in playback
        XCTAssertEqual(Double(rec.ir.directIndex), expected + 0.5 * 48000, accuracy: 60)
        let result = try XCTUnwrap(AcousticMetricsAnalyzer.analyze(records: [rec], room: room.dimensions))
        // The measured chain (sweep -> room -> noisy mic -> deconvolution) must reproduce the decay of
        // the clean synthetic RIR it was generated from (ground truth known exactly).
        let seconds = min(1.3, max(0.5, room.sabineRT60 * 1.4 + 0.1))
        let truth = ReverbAnalyzer.analyze(ir: ImpulseResponse(samples: room.impulseResponse(sampleRate: 48000, seconds: seconds, deviceColoration: false), sampleRate: 48000))
        let rt = try XCTUnwrap(result.reverb.midBandRT60)
        let rtTruth = try XCTUnwrap(truth.midBandRT60)
        XCTAssertEqual(rt, rtTruth, accuracy: rtTruth * 0.15, "measured mid-band RT60 \(rt) vs ground truth \(rtTruth)")
        XCTAssertGreaterThan(rt, 0.3)
        XCTAssertFalse(result.modes.isEmpty, "an untreated bedroom must show bass modes")
        // strongest detected modes should match predicted room modes more often than chance
        let matched = result.modes.prefix(5).filter { $0.matched != nil }.count
        XCTAssertGreaterThanOrEqual(matched, 2)
        XCTAssertLessThan(result.health.score, 85)
        XCTAssertFalse(result.recommendations.isEmpty)
    }

    func testTreatedStudioScoresBetterThanConcreteBox() throws {
        let a = try XCTUnwrap(AcousticMetricsAnalyzer.analyze(records: [measure(room: .treatedStudio).0], room: VirtualRoom.treatedStudio.dimensions))
        let b = try XCTUnwrap(AcousticMetricsAnalyzer.analyze(records: [measure(room: .concreteBox).0], room: VirtualRoom.concreteBox.dimensions))
        XCTAssertGreaterThan(a.health.score, b.health.score)
        XCTAssertLessThan(a.reverb.midBandRT60 ?? 9, b.reverb.midBandRT60 ?? 0)
    }

    func testAutoPEQReducesPeaksAndNeverBoosts() throws {
        let room = VirtualRoom.concreteBox
        let rec = measure(room: room).0
        let result = try XCTUnwrap(AcousticMetricsAnalyzer.analyze(records: [rec], room: room.dimensions))
        let sol = AutoPEQSolver.solve(response: result.response, baseline: result.baseline, bandSNRs: result.averagedBandSNR)
        XCTAssertFalse(sol.filters.isEmpty)
        XCTAssertLessThanOrEqual(sol.filters.count, 8)
        for f in sol.filters {
            XCTAssertLessThanOrEqual(f.gainDB, 0)
            XCTAssertGreaterThanOrEqual(f.gainDB, -12.001)
            XCTAssertTrue((2...12).contains(f.q))
            XCTAssertTrue((40...500).contains(f.frequency))
        }
        XCTAssertLessThan(sol.rmsAfter, sol.rmsBefore * 0.8)
        XCTAssertTrue(sol.correctionCurve.allSatisfy { $0 <= 0.001 })
    }

    func testVerificationLoopShowsRealImprovement() throws {
        let room = VirtualRoom.concreteBox
        let before = measure(room: room).0
        let analysis = try XCTUnwrap(AcousticMetricsAnalyzer.analyze(records: [before], room: room.dimensions))
        let sol = AutoPEQSolver.solve(response: analysis.response, baseline: analysis.baseline, bandSNRs: analysis.averagedBandSNR)
        let after = measure(room: room, eq: sol.filters, seed: 8).0
        let v = Verifier.verify(before: before, after: after, solution: sol, modes: analysis.modes)
        XCTAssertGreaterThan(v.improvementPercent, 15, "before \(v.rmsBefore) after \(v.rmsAfter)")
        XCTAssertLessThan(v.predictionErrorRMS, 2.5)
    }

    func testPEQExportFormats() {
        let f = [PEQFilter(frequency: 57.3, q: 8, gainDB: -6.2), PEQFilter(frequency: 128, q: 5, gainDB: -9)]
        let apo = PEQExport.equalizerAPO(f)
        XCTAssertTrue(apo.contains("Filter 1: ON PK Fc 57.3 Hz Gain -6.2 dB Q 8.00"))
        XCTAssertTrue(PEQExport.camillaDSP(f).contains("type: Peaking"))
        XCTAssertTrue(PEQExport.csv(f).hasPrefix("frequency_hz,q,gain_db"))
    }
}
