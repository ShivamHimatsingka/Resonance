import XCTest
import Metal
import simd
@testable import ResonanceKit

final class SimulationTests: XCTestCase {
    private func scene(_ l: Double, _ w: Double, _ h: Double) -> SimScene { SimScene(room: RoomDimensions(length: l, width: w, height: h)) }

    private func spectrumPeak(_ signal: [Double], dt: Double, from lo: Double, to hi: Double) -> Double {
        let fs = 1 / dt
        let n = 1 << 17
        let steps = signal.count
        let win = signal.enumerated().map { $0.element * (0.5 - 0.5 * cos(2 * Double.pi * Double($0.offset) / Double(steps - 1))) }
        let (re, im) = FFT.shared(size: n).forward(win)
        var best = 0.0, bf = 0.0
        for k in Int(lo * Double(n) / fs)...Int(hi * Double(n) / fs) {
            let m = re[k] * re[k] + im[k] * im[k]
            if m > best { best = m; bf = Double(k) * fs / Double(n) }
        }
        return bf
    }

    func testRigidBoxModesMatchTheory3D() {
        let s = scene(3.0, 2.4, 2.1)
        let grid = SimGrid3D(scene: s, baseAlpha: 0.0011, targetLongCells: 30)   // ≈ rigid walls
        XCTAssertEqual(grid.nx, 30); XCTAssertEqual(grid.ny, 24); XCTAssertEqual(grid.nz, 21)
        let sim = FDTD3DReference(grid: grid)
        let src = grid.cell(for: SIMD3(0.35, 0.3, 0.3))
        let probe = grid.cell(for: SIMD3(2.65, 2.1, 1.8))
        var signal: [Double] = []
        for i in 0..<5000 {
            let t = Double(i) * grid.dt
            let a = Double.pi * 150 * (t - 0.008)
            sim.step(source: i < 300 ? Float((1 - 2 * a * a) * exp(-a * a)) : 0, at: [src])
            signal.append(Double(sim.pressure(at: probe)))
            XCTAssertFalse(signal.last!.isNaN)
        }
        let c = Acoustics.speedOfSound
        let modes = [c / 6.0, c / 4.8, c / 4.2, (pow(c / 6.0, 2) + pow(c / 4.8, 2)).squareRoot()]   // (100),(010),(001),(110)
        for f in modes {
            let found = spectrumPeak(signal, dt: grid.dt, from: f - 4, to: f + 4)
            XCTAssertEqual(found, f, accuracy: 2.5, "mode near \(f) Hz")
        }
    }

    func testWallAdmittanceGivesTheoreticalDecay() throws {
        // x-walls absorb (β), y/z walls are rigid: the (1,0,0) axial mode decays at T60 = 13.8 L / (α_n c).
        let beta = 0.1
        var grid = SimGrid3D(scene: scene(4.0, 1.0, 1.0), baseAlpha: 0.0011, targetLongCells: 40)
        grid.faceBeta = [Float(beta), Float(beta), 0, 0, 0, 0]
        let sim = FDTD3DReference(grid: grid)
        let src = grid.cell(for: SIMD3(0.4, 0.5, 0.5))
        let probe = grid.cell(for: SIMD3(3.8, 0.5, 0.5))
        var signal: [Double] = []
        for i in 0..<9000 {
            let t = Double(i) * grid.dt
            let a = Double.pi * 90 * (t - 0.012)
            sim.step(source: i < 400 ? Float((1 - 2 * a * a) * exp(-a * a)) : 0, at: [src])
            signal.append(Double(sim.pressure(at: probe)))
        }
        let fs = 1 / grid.dt
        let f1 = Acoustics.speedOfSound / 8.0
        let band = BandSpectrum(samples: signal, sampleRate: fs).filtered(low: f1 * 0.7, high: f1 * 1.3, skirtOctaves: 0.2)
        let start = Int(0.05 * fs)
        let metrics = ReverbAnalyzer.decay(Array(band[start...]), sampleRate: fs)
        let alphaN = 4 * beta / pow(1 + beta, 2)
        let expected = 13.8155 * 4.0 / (alphaN * Acoustics.speedOfSound)
        let measured = try XCTUnwrap(metrics.t20 ?? metrics.edt)
        print("admittance decay: measured", measured, "expected", expected)
        XCTAssertEqual(measured, expected, accuracy: expected * 0.25)
    }

    func testPorousLayerBehavesLikeRealAbsorbers() {
        let panel = SimItemKind.acousticPanel
        XCTAssertGreaterThan(panel.absorption(at: 1000, thickness: 0.10), 0.8)
        XCTAssertLessThan(panel.absorption(at: 125, thickness: 0.10), 0.15)
        XCTAssertLessThan(panel.absorption(at: 125, thickness: 0.05), 0.05)
        XCTAssertGreaterThan(panel.absorption(at: 125, thickness: 0.20), panel.absorption(at: 125, thickness: 0.10) * 3)
        XCTAssertGreaterThan(SimItemKind.bassTrap.absorption(at: 125, thickness: 0.7), 0.55)
        XCTAssertGreaterThan(SimItemKind.bassTrap.lowFrequencyAlpha(thickness: 0.7), SimItemKind.acousticPanel.lowFrequencyAlpha(thickness: 0.10) * 3)
        XCTAssertLessThan(SimItemKind.curtain.midAlpha(thickness: 0.04), 0.6)
    }

    func testAdmittanceInversionRoundTrip() {
        for a in [0.02, 0.1, 0.3, 0.6] {
            let b = BoundaryAdmittance.beta(forStatisticalAlpha: a)
            XCTAssertEqual(BoundaryAdmittance.statisticalAlpha(beta: b), a, accuracy: 0.002)
        }
    }

    func testVoxelisationOfRoomAndMaterials() {
        var s = scene(4.0, 3.0, 2.5)
        s.add(s.makeItem(.acousticPanel, near: SIMD2(2, 0.05)))
        s.add(s.makeItem(.desk, near: SIMD2(2, 1.5)))
        s.add(s.makeItem(.bassTrap, near: SIMD2(0.1, 0.1)))
        s.add(s.makeItem(.ceilingCloud, near: SIMD2(2, 1.5)))
        let g = SimGrid3D(scene: s, baseAlpha: 0.15)
        XCTAssertEqual(Double(g.nx) * g.dx, 4.0, accuracy: g.dx)
        XCTAssertEqual(Double(g.nz) * g.dx, 2.5, accuracy: g.dx)
        let panel = g.cell(for: SIMD3(2, 0.05, 1.4))
        XCTAssertGreaterThan(g.cells[g.index(panel.x, panel.y, panel.z)].sigma, 1000)
        let belowPanel = g.cell(for: SIMD3(2, 0.05, 0.2))
        XCTAssertEqual(g.cells[g.index(belowPanel.x, belowPanel.y, belowPanel.z)].sigma, 0, "panel hangs at ear height, not floor to ceiling")
        let desk = g.cell(for: SIMD3(2, 1.5, 0.72))
        XCTAssertEqual(g.cells[g.index(desk.x, desk.y, desk.z)].solid, 1)
        let underDesk = g.cell(for: SIMD3(2, 1.5, 0.3))
        XCTAssertEqual(g.cells[g.index(underDesk.x, underDesk.y, underDesk.z)].solid, 0)
        let trap = g.cell(for: SIMD3(0.15, 0.15, 2.4))
        XCTAssertGreaterThan(g.cells[g.index(trap.x, trap.y, trap.z)].sigma, 500)
        let cloud = g.cell(for: SIMD3(2, 1.5, 2.45))
        XCTAssertGreaterThan(g.cells[g.index(cloud.x, cloud.y, cloud.z)].sigma, 1000)
        XCTAssertGreaterThan(g.faceBeta[0], 0.01)
    }

    func testPlacementSnapsToWallsCornersAndCeiling() {
        let s = scene(4, 3, 2.5)
        let p = s.makeItem(.acousticPanel, near: SIMD2(2, 0.3))
        XCTAssertEqual(p.center.y, 0.05, accuracy: 1e-9)
        XCTAssertEqual(p.z0, 0.8, accuracy: 1e-9)
        let b = s.makeItem(.bassTrap, near: SIMD2(3.8, 2.9))
        XCTAssertEqual(b.center, SIMD2(4, 3))
        XCTAssertEqual(b.z1, 2.5, accuracy: 1e-9)
        let c = s.makeItem(.ceilingCloud, near: SIMD2(2, 1.5))
        XCTAssertEqual(c.z1, 2.5, accuracy: 1e-9)
        for hint in [PlacementHint.cornerBassTraps, .sideWallFirstReflections, .frontWallBehindSpeakers, .parallelWallsBroadband] {
            let items = TreatmentPlanner.items(for: hint, scene: s)
            XCTAssertFalse(items.isEmpty)
            for i in items { XCTAssertTrue(i.center.x >= -0.001 && i.center.x <= 4.001 && i.center.y >= -0.001 && i.center.y <= 3.001) }
        }
    }
}

final class GPUSimulationTests: XCTestCase {
    private func controller(_ s: SimScene) throws -> WaveSimulationController {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        return try XCTUnwrap(WaveSimulationController(scene: s, baseAlpha: 0.15), "Metal pipelines failed to build")
    }

    func testGPUMatchesCPUReference() throws {
        var s = SimScene(room: RoomDimensions(length: 3.0, width: 2.4, height: 2.1))
        s.add(s.makeItem(.acousticPanel, near: SIMD2(1.5, 0.05)))
        s.add(s.makeItem(.desk, near: SIMD2(1.5, 1.2)))
        s.add(s.makeItem(.bassTrap, near: SIMD2(2.9, 2.3)))
        let c = try controller(s)
        let grid = SimGrid3D(scene: s, baseAlpha: 0.15, targetLongCells: 40)
        let sources = [grid.cell(for: SIMD3(0.4, 0.8, 1.1)), grid.cell(for: SIMD3(0.4, 1.6, 1.1))]
        let steps = 400
        let amp: (Int) -> Float = { i in Float(SimSource.ricker(t: Double(i) * grid.dt, f0: 200) * 0.4) }
        let gpu = try XCTUnwrap(c.runPressureField(grid: grid, steps: steps, sources: sources, amplitude: amp))
        let cpu = FDTD3DReference(grid: grid)
        for i in 0..<steps { cpu.step(source: amp(i), at: sources) }
        var maxRef: Float = 0, maxDiff: Float = 0
        for i in 0..<grid.cellCount { maxRef = max(maxRef, abs(cpu.p[i])); maxDiff = max(maxDiff, abs(cpu.p[i] - gpu[i])) }
        print("GPU vs CPU: max field", maxRef, "max difference", maxDiff)
        XCTAssertGreaterThan(maxRef, 1e-3)
        XCTAssertLessThan(maxDiff, maxRef * 2e-3)
    }

    func testGPUToneAndPulsesStayStable() throws {
        let c = try controller(SimScene(room: RoomDimensions(length: 3.9, width: 3.2, height: 2.5)))
        c.excitation = .tone(45)
        var r = c.runForTesting(steps: 6000)
        XCTAssertFalse(r.hasNaN); XCTAssertGreaterThan(r.maxAbs, 1e-3)
        r = c.runForTesting(steps: 20000)
        XCTAssertFalse(r.hasNaN); XCTAssertLessThan(r.maxAbs, 100)
        c.excitation = .pulses
        r = c.runForTesting(steps: 6000)
        XCTAssertFalse(r.hasNaN); XCTAssertGreaterThan(r.maxAbs, 1e-4)
    }

    func testSimulatedResponseShowsTheRoomsModes() throws {
        let room = RoomDimensions(length: 3.9, width: 3.2, height: 2.5)
        let s = SimScene(room: room)
        let c = try controller(s)
        let t0 = Date()
        let resp = try XCTUnwrap(c.simulateResponse(scene: s, baseAlpha: 0.12, seconds: 0.7))
        print("simulateResponse took", Date().timeIntervalSince(t0), "s")
        let base = BaselineEstimator.baseline(for: resp.smoothed(fraction: 24).db)
        let modes = ModeDetector.detect(response: resp, baseline: base, bandSNRs: [], room: room)
        let predicted = RoomModeCalculator.predictedModes(room: room, maxFrequency: 300)
        print("simulated peaks:", modes.map { String(format: "%.1f", $0.frequency) })
        XCTAssertGreaterThanOrEqual(modes.count, 3)
        let matched = modes.filter { RoomModeCalculator.match(frequency: $0.frequency, in: predicted) != nil }.count
        XCTAssertGreaterThanOrEqual(Double(matched) / Double(modes.count), 0.7)
        // the lowest axial mode (length) must be present
        XCTAssertTrue(modes.contains { abs($0.frequency - 343.0 / 7.8) < 2.5 }, "no peak near 44 Hz")
    }

    func testBassTrapsReduceSimulatedModePeaks() throws {
        let room = RoomDimensions(length: 3.9, width: 3.2, height: 2.5)
        let bare = SimScene(room: room)
        var treated = bare
        for p in [SIMD2(0.1, 0.1), SIMD2(0.1, 3.1), SIMD2(3.8, 0.1), SIMD2(3.8, 3.1)] { treated.add(treated.makeItem(.bassTrap, near: p)) }
        let c = try controller(bare)
        let a = try XCTUnwrap(c.simulateResponse(scene: bare, baseAlpha: 0.08))
        let b = try XCTUnwrap(c.simulateResponse(scene: treated, baseAlpha: 0.08))
        func peakProminence(_ r: FrequencyResponse) -> Double {
            let sm = r.smoothed(fraction: 24).db
            let base = BaselineEstimator.baseline(for: sm)
            let lo = FrequencyGrid.index(nearest: 35), hi = FrequencyGrid.index(nearest: 150)
            return (lo...hi).map { sm[$0] - base[$0] }.max() ?? 0
        }
        let pa = peakProminence(a), pb = peakProminence(b)
        print("max bass peak: bare", pa, "with traps", pb)
        XCTAssertLessThan(pb, pa - 1.0, "four deep corner traps must visibly tame the bass peaks")
    }
}

import ImageIO
import UniformTypeIdentifiers

final class Render3DTests: XCTestCase {
    private func writePNG(_ image: CGImage, name: String) {
        let dir = ProcessInfo.processInfo.environment["RESONANCE_SNAPSHOT_DIR"] ?? NSTemporaryDirectory()
        let url = URL(fileURLWithPath: dir).appendingPathComponent(name)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(dest, image, nil)
        CGImageDestinationFinalize(dest)
        print("snapshot:", url.path)
    }

    private func bedroom() -> SimScene {
        var s = SimScene(room: RoomDimensions(length: 3.9, width: 3.2, height: 2.5))
        s.add(s.makeItem(.bassTrap, near: SIMD2(0.1, 0.1)))
        s.add(s.makeItem(.bassTrap, near: SIMD2(3.8, 3.1)))
        s.add(s.makeItem(.acousticPanel, near: SIMD2(2.0, 0.1)))
        s.add(s.makeItem(.curtain, near: SIMD2(3.85, 1.0)))
        s.add(s.makeItem(.desk, near: SIMD2(3.0, 2.4)))
        s.add(s.makeItem(.sofa, near: SIMD2(1.6, 2.7)))
        s.add(s.makeItem(.ceilingCloud, near: SIMD2(2.4, 1.6)))
        s.add(s.makeItem(.glassWindow, near: SIMD2(2.6, 3.19)))
        return s
    }

    func testRender3DSceneIsNotBlankAndShowsField() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let c = try XCTUnwrap(WaveSimulationController(scene: bedroom(), baseAlpha: 0.15))
        c.excitation = .tone(87)
        c.displayMode = .levelMap
        let img = try XCTUnwrap(c.renderSnapshot(width: 1100, height: 700, simulateSteps: 9000))
        writePNG(img, name: "scene3d_level.png")
        c.excitation = .pulses
        c.displayMode = .live
        let img2 = try XCTUnwrap(c.renderSnapshot(width: 1100, height: 700, simulateSteps: 700))
        writePNG(img2, name: "scene3d_waves.png")
        // not blank: pixel variance
        let data = try XCTUnwrap(img.dataProvider?.data as Data?)
        var sum = 0.0, sum2 = 0.0
        for i in stride(from: 0, to: data.count, by: 4) { let v = Double(data[i]) + Double(data[i + 1]) + Double(data[i + 2]); sum += v; sum2 += v * v }
        let n = Double(data.count / 4)
        XCTAssertGreaterThan(sum2 / n - (sum / n) * (sum / n), 100)
    }

    func testPhotorealFrameRendersInRealTime() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let c = try XCTUnwrap(WaveSimulationController(scene: bedroom(), baseAlpha: 0.15))
        c.excitation = .tone(60)
        c.displayMode = .levelMap
        _ = try XCTUnwrap(c.renderSnapshot(width: 800, height: 500, simulateSteps: 200))   // warm-up
        let img = try XCTUnwrap(c.renderSnapshot(width: 1650, height: 1050, simulateSteps: 0))
        writePNG(img, name: "scene3d_hires.png")
        print("3D frame 1650x1050: GPU \(String(format: "%.1f", c.lastSnapshotGPUMilliseconds)) ms")
        XCTAssertGreaterThan(c.lastSnapshotGPUMilliseconds, 0)
        XCTAssertLessThan(c.lastSnapshotGPUMilliseconds, 60, "a full 3-D frame must stay interactive")
        // detail check: lots of distinct luminance values (procedural materials, shadows), not flat colour
        let data = try XCTUnwrap(img.dataProvider?.data as Data?)
        var hist = Set<UInt8>()
        for i in stride(from: 0, to: data.count, by: 4 * 37) { hist.insert(data[i + 1] / 4) }
        XCTAssertGreaterThan(hist.count, 40)
    }

    func testCameraProjectionRoundTripAndPicking() {
        let room = RoomDimensions(length: 4, width: 3, height: 2.5)
        let cam = OrbitCamera.defaultCamera(room: room)
        let p = SIMD3(1.2, 2.0, 1.1)
        let n = cam.project(p, aspect: 1.5)!
        let r = cam.ray(forNormalized: n, aspect: 1.5)
        // the ray through the projected point passes through p
        let t = simd_dot(p - r.origin, r.direction)
        XCTAssertLessThan(simd_distance(r.origin + r.direction * t, p), 1e-6)
        var scene = SimScene(room: room)
        scene.speakers = [SIMD2(0.6, 0.9), SIMD2(0.6, 2.1)]
        let sp = cam.project(SIMD3(0.6, 0.9, scene.speakerHeight), aspect: 1.5)!
        let ray = cam.ray(forNormalized: sp, aspect: 1.5)
        XCTAssertEqual(RoomPicking.pick(origin: ray.origin, direction: ray.direction, scene: scene), .speaker(0))
        let ground = RoomPicking.groundPoint(origin: ray.origin, direction: ray.direction, height: scene.speakerHeight)!
        XCTAssertEqual(ground.x, 0.6, accuracy: 1e-6)
        // looking at the middle of the screen hits some room surface
        let mid = cam.ray(forNormalized: SIMD2(0.5, 0.5), aspect: 1.5)
        if case .surface = RoomPicking.pick(origin: mid.origin, direction: mid.direction, scene: scene) {} else { XCTFail("expected a surface hit") }
    }

    func testMaterialVolumeMarksObstacles() {
        let s = bedroom()
        let g = SimGrid3D(scene: s, baseAlpha: 0.15)
        let vol = g.materialVolume()
        var ids = Set<UInt8>()
        for i in 0..<g.cellCount where vol[4 * i + 1] != 0 { ids.insert(vol[4 * i + 1]); XCTAssertGreaterThan(vol[4 * i], 30) }
        XCTAssertTrue(ids.isSuperset(of: [1, 2, 3, 4, 5, 6]), "ids found: \(ids)")
    }
}
