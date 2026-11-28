import XCTest
import simd
@testable import ResonanceKit

final class FeatureTests: XCTestCase {
    private func demoAnalysis(_ room: VirtualRoom, seed: UInt64 = 7) -> AnalysisResult {
        let sweep = SweepGenerator.make(SweepConfiguration(duration: 5, sampleRate: 48000))
        let rec = room.recording(playback: sweep.playbackSignal(leadIn: 0.5, tail: 3.5), sampleRate: 48000, seed: seed)
        let r = MeasurementProcessor.process(recording: rec, sweep: sweep, label: "t", source: "demo")
        return AcousticMetricsAnalyzer.analyze(records: [r], room: room.dimensions)!
    }

    func testRoomSizeEstimateFromMeasurement() throws {
        let room = VirtualRoom.smallBedroom
        let a = demoAnalysis(room)
        let est = try XCTUnwrap(RoomSizeEstimator.estimate(modes: a.modes))
        print("estimated", est.dimensions, "score", est.score, "matched", est.matchedPeaks, "/", est.totalPeaks, est.confidence)
        // The longest dimension is excited most strongly: it must be recovered closely.
        XCTAssertEqual(est.dimensions.length, room.dimensions.length, accuracy: 0.25)
        XCTAssertEqual(est.dimensions.width, room.dimensions.width, accuracy: 0.2)
        XCTAssertEqual(est.dimensions.height, room.dimensions.height, accuracy: 0.2)
        XCTAssertGreaterThanOrEqual(est.matchedPeaks, 3)
    }

    func testRoomSizeEstimateRefusesWithoutData() {
        XCTAssertNil(RoomSizeEstimator.estimate(modes: []))
    }

    func testTreatmentsReducePredictedRT60() {
        let room = RoomDimensions(length: 4, width: 3.5, height: 2.5)
        var scene = SimScene(room: room)
        let before = RoomAuralizer.predictedRT60(room: room, measuredRT60: 0.8, items: [])
        XCTAssertEqual(before.before, 0.8, accuracy: 0.01)
        XCTAssertEqual(before.after, 0.8, accuracy: 0.01)
        scene.items = [scene.makeItem(.acousticPanel, near: SIMD2(2, 0.1)), scene.makeItem(.curtain, near: SIMD2(2, 3.4)),
                       scene.makeItem(.bassTrap, near: SIMD2(0.1, 0.1)), scene.makeItem(.sofa, near: SIMD2(2.5, 1.7))]
        let after = RoomAuralizer.predictedRT60(room: room, measuredRT60: 0.8, items: scene.items)
        XCTAssertLessThan(after.after, 0.8 * 0.95)
    }

    func testBassTrapsAbsorbBassButThinPanelsDoNot() {
        let room = RoomDimensions(length: 4, width: 3.5, height: 2.5)
        let scene = SimScene(room: room)
        let thin = scene.makeItem(.acousticPanel, near: SIMD2(2, 0.1), thickness: 0.05)
        let trap = scene.makeItem(.bassTrap, near: SIMD2(0.1, 0.1))
        let lowThin = RoomAuralizer.absorption(base: 0.1, room: room, items: [thin], low: true)
        let highThin = RoomAuralizer.absorption(base: 0.1, room: room, items: [thin], low: false)
        let lowTrap = RoomAuralizer.absorption(base: 0.1, room: room, items: [trap], low: true)
        XCTAssertLessThan(lowThin.side - 0.1, 0.3 * (highThin.side - 0.1), "thin panel must do far less in the bass")
        XCTAssertGreaterThan(lowTrap.frontBack - 0.1, 0.01)
    }

    func testAuralizedRoomWithTreatmentsDecaysFaster() {
        let room = RoomDimensions(length: 4, width: 3.2, height: 2.5)
        var scene = SimScene(room: room)
        let base = RoomAuralizer.baseAlpha(room: room, measuredRT60: 0.8)
        let bare = RoomAuralizer.renderRIR(room: room, speakers: scene.speakers, listener: scene.listener, baseAlpha: base, items: [], sampleRate: 24000, seconds: 0.9)
        scene.items = TreatmentPlanner.items(for: .sideWallFirstReflections, scene: scene) + TreatmentPlanner.items(for: .cornerBassTraps, scene: scene) + TreatmentPlanner.items(for: .parallelWallsBroadband, scene: scene)
        let treated = RoomAuralizer.renderRIR(room: room, speakers: scene.speakers, listener: scene.listener, baseAlpha: base, items: scene.items, sampleRate: 24000, seconds: 0.9)
        func lateEnergy(_ h: [Double]) -> Double { h[(h.count / 3)...].reduce(0) { $0 + $1 * $1 } }
        XCTAssertLessThan(lateEnergy(treated), lateEnergy(bare) * 0.8)
        XCTAssertFalse(bare.contains { $0.isNaN })
    }

    func testAuralizationProducesLoopableBuffers() {
        let room = RoomDimensions(length: 3.5, width: 3, height: 2.5)
        let scene = SimScene(room: room)
        let r = RoomAuralizer.auralize(room: room, scene: scene, measuredRT60: 0.5, sampleRate: 16000, seconds: 3)
        XCTAssertEqual(r.current.count, 48000)
        XCTAssertEqual(r.treated.count, 48000)
        XCTAssertGreaterThan(r.current.map { abs($0) }.max() ?? 0, 0.1)
    }

    func testSelfTestPassesOnVirtualRoom() throws {
        let r = try XCTUnwrap(AccuracySelfTest.run())
        print("self-test:", r)
        XCTAssertTrue(r.passed)
    }

    func testTrustChecksReflectData() {
        let a = demoAnalysis(.smallBedroom)
        XCTAssertFalse(a.trust.isEmpty)
        XCTAssertEqual(a.trust.first { $0.title == "Number of positions" }?.status, .caution) // single position
        XCTAssertEqual(a.trust.first { $0.title == "Bass signal-to-noise" }?.status, .good)
    }
}
