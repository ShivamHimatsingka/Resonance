import XCTest
import Metal
import simd
@testable import ResonanceKit

final class SimulationTests: XCTestCase {
    private func scene(_ l: Double = 3.0, _ w: Double = 2.0) -> SimScene {
        SimScene(room: RoomDimensions(length: l, width: w, height: 2.5))
    }

    func testFDTDModeFrequenciesMatchTheory() {
        let s = scene()
        let grid = SimGrid(scene: s, size: 96)
        let sim = FDTDReference(grid: grid)
        let src = grid.cell(for: SIMD2(0.35, 0.3))
        let probe = grid.cell(for: SIMD2(2.6, 1.65))
        var signal: [Double] = []
        let steps = 6000
        for i in 0..<steps {
            let t = Double(i) * sim.dt
            let a = Double.pi * 300 * (t - 0.004)
            let ricker = Float((1 - 2 * a * a) * exp(-a * a))
            sim.step(source: i < 200 ? ricker : 0, at: src)
            signal.append(Double(sim.pressure(at: probe)))
            XCTAssertFalse(signal.last!.isNaN)
        }
        let fs = 1 / sim.dt
        let n = 1 << 17
        let win = signal.enumerated().map { $0.element * (0.5 - 0.5 * cos(2 * Double.pi * Double($0.offset) / Double(steps - 1))) }
        let (re, im) = FFT.shared(size: n).forward(win)
        func peak(in lo: Double, _ hi: Double) -> Double {
            var best = 0.0, bf = 0.0
            for k in Int(lo * Double(n) / fs)...Int(hi * Double(n) / fs) {
                let m = re[k] * re[k] + im[k] * im[k]
                if m > best { best = m; bf = Double(k) * fs / Double(n) }
            }
            return bf
        }
        let c = Acoustics.speedOfSound
        XCTAssertEqual(peak(in: 48, 66), c / (2 * 3.0), accuracy: 3)
        XCTAssertEqual(peak(in: 75, 96), c / (2 * 2.0), accuracy: 3)
    }

    func testFDTDIsStableAndAbsorbersRemoveEnergy() {
        func energyAfter(_ items: [SimItem]) -> Double {
            var s = scene()
            s.items = items
            let grid = SimGrid(scene: s, size: 96)
            let sim = FDTDReference(grid: grid)
            let src = grid.cell(for: SIMD2(1.0, 1.0))
            for i in 0..<4500 {
                let t = Double(i) * sim.dt
                let a = Double.pi * 600 * (t - 0.002)
                sim.step(source: i < 60 ? Float((1 - 2 * a * a) * exp(-a * a)) : 0, at: src)
            }
            let e = sim.totalEnergy
            XCTAssertTrue(e.isFinite)
            return e
        }
        let base = energyAfter([])
        let s = scene()
        let treated = energyAfter([
            s.makeItem(.acousticPanel, near: SIMD2(1.5, 0.01)), s.makeItem(.acousticPanel, near: SIMD2(1.5, 1.99)),
            s.makeItem(.acousticPanel, near: SIMD2(0.01, 1.0)), s.makeItem(.acousticPanel, near: SIMD2(2.99, 1.0)),
            s.makeItem(.bassTrap, near: SIMD2(0.1, 0.1)), s.makeItem(.bassTrap, near: SIMD2(2.9, 1.9))])
        XCTAssertGreaterThan(base, 0)
        XCTAssertLessThan(treated, base * 0.9, "absorbers should dissipate energy (base \(base), treated \(treated))")
    }

    func testRasterizerWallsAndMaterials() {
        var s = scene()
        s.add(s.makeItem(.acousticPanel, near: SIMD2(1.5, 0.02)))
        s.add(s.makeItem(.desk, near: SIMD2(1.5, 1.0)))
        let g = SimGrid(scene: s, size: 128)
        let n = g.n
        XCTAssertEqual(g.solid[0], 1)                                           // outside is rigid
        XCTAssertEqual(g.solid[(g.originY + 5) * n + g.originX + 5], 0)         // interior is air
        let panel = g.cell(for: SIMD2(1.5, 0.05))
        XCTAssertGreaterThan(g.sigma[panel.y * n + panel.x], 1000)              // porous layer
        let desk = g.cell(for: SIMD2(1.5, 1.0))
        XCTAssertEqual(g.solid[desk.y * n + desk.x], 1)                         // furniture is rigid
        XCTAssertEqual(Double(g.cellsX) * g.dx, 3.0, accuracy: g.dx)
    }

    func testPlacementSnapsToWallsAndCorners() {
        let s = scene(4, 3)
        let p = s.makeItem(.acousticPanel, near: SIMD2(2, 0.3))
        XCTAssertEqual(p.center.y, 0.05, accuracy: 1e-9)
        let b = s.makeItem(.bassTrap, near: SIMD2(3.8, 2.9))
        XCTAssertEqual(b.center, SIMD2(4, 3))
        for hint in [PlacementHint.cornerBassTraps, .sideWallFirstReflections, .frontWallBehindSpeakers, .parallelWallsBroadband] {
            let items = TreatmentPlanner.items(for: hint, scene: s)
            XCTAssertFalse(items.isEmpty)
            for i in items {
                XCTAssertTrue(i.center.x >= -0.001 && i.center.x <= 4.001 && i.center.y >= -0.001 && i.center.y <= 3.001)
            }
        }
    }

    func testMetalShadersCompileAndRun() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let controller = try XCTUnwrap(WaveSimulationController(scene: scene(4.5, 3.5)), "Metal pipelines failed to build")
        controller.excitation = .tone(128)
        XCTAssertGreaterThan(controller.aspectRatio, 1)
        let mid = controller.normalizedPoint(forRoom: SIMD2(2.25, 1.75))
        XCTAssertEqual(mid.x, 0.5, accuracy: 0.02)
        let back = controller.roomPoint(forNormalized: mid)
        XCTAssertEqual(back.x, 2.25, accuracy: 0.05)
    }
}

final class GPUSimulationTests: XCTestCase {
    func testGPUTonePropagatesWithoutNaN() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let c = try XCTUnwrap(WaveSimulationController(scene: SimScene(room: RoomDimensions(length: 3.9, width: 3.2, height: 2.5))))
        c.excitation = .tone(45)
        var r = c.runForTesting(steps: 4000)
        print("GPU tone after 4000 steps:", r)
        XCTAssertFalse(r.hasNaN)
        XCTAssertGreaterThan(r.maxAbs, 0.01)
        r = c.runForTesting(steps: 20000)
        print("GPU tone after 24000 steps:", r)
        XCTAssertFalse(r.hasNaN)
        XCTAssertLessThan(r.maxAbs, 1000)
        c.excitation = .pulses
        r = c.runForTesting(steps: 6000)
        print("GPU pulses:", r)
        XCTAssertFalse(r.hasNaN)
        XCTAssertGreaterThan(r.maxAbs, 0.001)
    }
}

final class GPUTreatmentTests: XCTestCase {
    func testTreatmentsStayStable() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var scene = SimScene(room: RoomDimensions(length: 3.9, width: 3.2, height: 2.5))
        let c = try XCTUnwrap(WaveSimulationController(scene: scene))
        c.excitation = .tone(45)
        _ = c.runForTesting(steps: 3000)
        scene.items.append(scene.makeItem(.bassTrap, near: SIMD2(0.1, 0.1)))
        scene.items.append(scene.makeItem(.bassTrap, near: SIMD2(3.8, 3.1)))
        c.scene = scene
        var last: Float = 0
        for i in 0..<6 {
            let r = c.runForTesting(steps: 4000)
            print("with traps chunk", i, r)
            XCTAssertFalse(r.hasNaN)
            last = r.maxAbs
        }
        XCTAssertLessThan(last, 500, "field must not blow up with absorbers present")
    }
}
