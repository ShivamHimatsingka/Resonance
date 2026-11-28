import SwiftUI
import MetalKit
import simd
import ResonanceKit

struct MetalWaveView: NSViewRepresentable {
    let controller: WaveSimulationController
    var reduceMotion: Bool

    func makeNSView(context: Context) -> MTKView {
        let view = MTKView()
        controller.configure(view)
        return view
    }

    func updateNSView(_ view: MTKView, context: Context) {
        view.preferredFramesPerSecond = reduceMotion ? 12 : 60
    }
}

/// Live Metal wave sandbox with draggable speakers/listener, treatment tools and ray/node overlays.
struct WaveSimView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.undoManager) private var undo

    private enum DragTarget { case speaker(Int), listener }
    @State private var dragTarget: DragTarget?
    @State private var dragStart: CGPoint?

    var body: some View {
        if let sim = model.sim {
            VStack(alignment: .leading, spacing: 8) {
                toolPalette(sim)
                GeometryReader { geo in
                    ZStack {
                        MetalWaveView(controller: sim, reduceMotion: reduceMotion)
                        Canvas { ctx, size in drawOverlay(ctx, size, sim) }
                            .allowsHitTesting(false)
                        Color.clear
                            .contentShape(Rectangle())
                            .gesture(drag(sim, size: geo.size))
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.white.opacity(0.08)))
                }
                .aspectRatio(sim.aspectRatio, contentMode: .fit)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Room acoustic wave simulation, top-down view")
                .accessibilityValue(accessibilitySummary)
                .accessibilityAddTraits(.allowsDirectInteraction)

            }
            .onAppear {
                if reduceMotion {
                    sim.displayMode = .steadyState
                    if model.excitedMode == nil { model.exciteMode(model.analysis?.modes.first?.frequency ?? 100) }
                }
            }
        } else {
            ContentUnavailableView("Metal is not available", systemImage: "cpu", description: Text("The wave simulator needs a Metal-capable GPU."))
        }
    }

    private var accessibilitySummary: String {
        let items = model.scene.items.count
        let tone = model.excitedMode.map { String(format: "Exciting %.0f hertz.", $0) } ?? "Showing pulses."
        return "\(items) treatment item\(items == 1 ? "" : "s") placed. \(tone) Listener at \(model.formatLength(model.scene.listener.x)) from the front wall."
    }

    // MARK: Tool palette

    private func toolPalette(_ sim: WaveSimulationController) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 4) {
                ForEach(SimTool.allCases) { t in
                    Button { model.tool = t } label: {
                        Image(systemName: t.symbol).frame(width: 26, height: 22)
                    }
                    .buttonStyle(.bordered)
                    .tint(model.tool == t ? Color.electricCyan : nil)
                    .help(t.rawValue)
                    .accessibilityLabel(t.rawValue)
                    .accessibilityAddTraits(model.tool == t ? .isSelected : [])
                }
                Divider().frame(height: 20)
                Menu {
                    Button("Pulses (show wavefronts)") { model.exciteMode(nil) }
                    if let a = model.analysis {
                        Divider()
                        ForEach(a.modes.prefix(8)) { m in
                            Button(String(format: "%.0f Hz mode (+%.1f dB)", m.frequency, m.prominenceDB)) { model.exciteMode(m.frequency) }
                        }
                    }
                    Divider()
                    ForEach([45.0, 60.0, 80.0, 100.0, 128.0, 160.0, 200.0], id: \.self) { f in
                        Button(String(format: "Tone %.0f Hz", f)) { model.exciteMode(f) }
                    }
                } label: {
                    Label(model.excitedMode.map { String(format: "%.0f Hz", $0) } ?? "Excite Mode", systemImage: "waveform.path.ecg")
                }
                .menuStyle(.borderlessButton).fixedSize()
                .help("Drive the speakers at a detected room-mode frequency to reveal antinodes (red) and nulls (dark)")
                Button { model.clearTreatments(undo: undo) } label: { Image(systemName: "trash") }
                    .buttonStyle(.bordered)
                    .disabled(model.scene.items.isEmpty)
                    .help("Clear Treatments")
                    .accessibilityLabel("Clear Treatments")
            }
            .padding(6)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))

            HStack(spacing: 10) {
                Toggle("Reflection paths", isOn: $model.showRays).toggleStyle(.checkbox)
                Picker("Display", selection: Binding(get: { sim.displayMode.rawValue }, set: { sim.displayMode = WaveDisplayMode(rawValue: $0) ?? .live; objectWillChange() })) {
                    Text("Live").tag(0)
                    Text("Heatmap").tag(1)
                }
                .pickerStyle(.segmented).frame(width: 150).labelsHidden()
                .accessibilityLabel("Display mode")
                Text("Speed").font(.caption)
                Slider(value: $model.stepsPerFrame, in: 20...300).frame(width: 90)
                    .accessibilityLabel("Simulation speed")
                Text("Brightness").font(.caption)
                Slider(value: $model.brightness, in: 0.3...3).frame(width: 70)
                    .accessibilityLabel("Simulation brightness")
                Text(String(format: "×%.2f real time", sim.timeScale)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            .font(.caption)
            .padding(6)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))

            Text("Illustrative 2D model: not a prediction of your room")
                .font(.caption2).foregroundStyle(.secondary)
                .padding(.horizontal, 8).padding(.vertical, 3)
                .background(.regularMaterial, in: Capsule())
        }
    }

    private func objectWillChange() { model.objectWillChange.send() }

    // MARK: Gestures

    private func drag(_ sim: WaveSimulationController, size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                let p = roomPoint(value.location, size, sim)
                if dragStart == nil {
                    dragStart = value.startLocation
                    let sp = roomPoint(value.startLocation, size, sim)
                    switch model.tool {
                    case .moveSpeakers:
                        let nearest = model.scene.speakers.enumerated().min { simd_distance($0.element, sp) < simd_distance($1.element, sp) }
                        if let n = nearest, simd_distance(n.element, sp) < 0.8 { dragTarget = .speaker(n.offset) }
                    case .moveListener:
                        if simd_distance(model.scene.listener, sp) < 0.8 { dragTarget = .listener }
                    default: break
                    }
                }
                switch dragTarget {
                case .speaker(let i): model.scene.speakers[i] = model.scene.clamped(p)
                case .listener: model.scene.listener = model.scene.clamped(p)
                case nil: break
                }
            }
            .onEnded { value in
                defer { dragTarget = nil; dragStart = nil }
                let moved = hypot(value.location.x - value.startLocation.x, value.location.y - value.startLocation.y)
                if dragTarget != nil { sim.resetField(); return }
                if moved < 6, let kind = model.tool.itemKind {
                    model.place(kind, near: roomPoint(value.location, size, sim), undo: undo)
                }
            }
    }

    private func roomPoint(_ p: CGPoint, _ size: CGSize, _ sim: WaveSimulationController) -> SIMD2<Double> {
        sim.roomPoint(forNormalized: SIMD2(Double(p.x / max(size.width, 1)), Double(p.y / max(size.height, 1))))
    }

    // MARK: Overlay

    private func drawOverlay(_ ctx: GraphicsContext, _ size: CGSize, _ sim: WaveSimulationController) {
        func pt(_ p: SIMD2<Double>) -> CGPoint {
            let n = sim.normalizedPoint(forRoom: p)
            return CGPoint(x: n.x * size.width, y: n.y * size.height)
        }
        let scene = model.scene

        // Nodal lines for the excited mode when it matches a predicted axial/tangential mode.
        if let f = model.excitedMode, let m = RoomModeCalculator.match(frequency: f, in: RoomModeCalculator.predictedModes(room: model.room)) {
            var path = Path()
            if m.nx > 0 {
                for k in 0..<m.nx {
                    let x = (Double(k) + 0.5) * scene.length / Double(m.nx)
                    path.move(to: pt(SIMD2(x, 0))); path.addLine(to: pt(SIMD2(x, scene.width)))
                }
            }
            if m.ny > 0 {
                for k in 0..<m.ny {
                    let y = (Double(k) + 0.5) * scene.width / Double(m.ny)
                    path.move(to: pt(SIMD2(0, y))); path.addLine(to: pt(SIMD2(scene.length, y)))
                }
            }
            ctx.stroke(path, with: .color(.white.opacity(0.35)), style: StrokeStyle(lineWidth: 1, dash: [5, 5]))
            let label = Text("predicted nodes \(m.kind.rawValue.lowercased()) \(m.label)").font(.caption2).foregroundStyle(.white.opacity(0.7))
            ctx.draw(label, at: CGPoint(x: size.width / 2, y: size.height - 10))
        }

        // Reflection ray paths (direct + first-order wall reflections).
        if model.showRays {
            let l = scene.listener
            for s in scene.speakers {
                var direct = Path(); direct.move(to: pt(s)); direct.addLine(to: pt(l))
                ctx.stroke(direct, with: .color(Color.electricCyan.opacity(0.55)), lineWidth: 1)
                let images: [(SIMD2<Double>, SIMD2<Double>, SIMD2<Double>)] = [
                    (SIMD2(-s.x, s.y), SIMD2(0, 0), SIMD2(0, 1)),
                    (SIMD2(2 * scene.length - s.x, s.y), SIMD2(scene.length, 0), SIMD2(0, 1)),
                    (SIMD2(s.x, -s.y), SIMD2(0, 0), SIMD2(1, 0)),
                    (SIMD2(s.x, 2 * scene.width - s.y), SIMD2(0, scene.width), SIMD2(1, 0))
                ]
                for (img, origin, dir) in images {
                    // Intersect segment img→listener with the wall line origin + t·dir.
                    let d = l - img
                    let denom = d.x * dir.y - d.y * dir.x
                    guard abs(denom) > 1e-9 else { continue }
                    let diff = origin - img
                    let tRay = (diff.x * dir.y - diff.y * dir.x) / denom
                    guard tRay > 0 && tRay < 1 else { continue }
                    let hit = img + d * tRay
                    guard hit.x >= -0.01, hit.x <= scene.length + 0.01, hit.y >= -0.01, hit.y <= scene.width + 0.01 else { continue }
                    var path = Path(); path.move(to: pt(s)); path.addLine(to: pt(hit)); path.addLine(to: pt(l))
                    ctx.stroke(path, with: .color(Color.amber.opacity(0.5)), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
                }
            }
        }

        // Treatment outlines.
        for item in scene.items {
            let a = pt(item.center - item.size / 2), b = pt(item.center + item.size / 2)
            let rect = CGRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(b.x - a.x), height: abs(b.y - a.y))
            if item.kind == .bassTrap {
                let c = pt(item.center)
                ctx.draw(Text("bass trap").font(.system(size: 8)).foregroundStyle(.white.opacity(0.8)), at: CGPoint(x: c.x + (c.x < size.width / 2 ? 28 : -28), y: c.y + (c.y < size.height / 2 ? 14 : -14)))
            } else {
                ctx.stroke(Path(roundedRect: rect.insetBy(dx: -1, dy: -1), cornerRadius: 2), with: .color(.white.opacity(0.55)), lineWidth: 0.8)
            }
        }

        // Speakers and listener.
        for (i, s) in scene.speakers.enumerated() {
            let c = pt(s)
            ctx.fill(Path(ellipseIn: CGRect(x: c.x - 9, y: c.y - 9, width: 18, height: 18)), with: .color(Color.electricCyan))
            ctx.draw(Text(i == 0 ? "L" : "R").font(.system(size: 10, weight: .bold)).foregroundStyle(Color.obsidian), at: c)
        }
        let lc = pt(scene.listener)
        ctx.fill(Path(ellipseIn: CGRect(x: lc.x - 10, y: lc.y - 10, width: 20, height: 20)), with: .color(.white))
        ctx.draw(Text(Image(systemName: "laptopcomputer")).font(.system(size: 11)).foregroundStyle(Color.obsidian), at: lc)
    }
}

struct FixView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        VStack(spacing: 12) {
            WaveSimView()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            HStack(alignment: .top, spacing: 14) {
                GroupBox("Auto-PEQ") {
                    if model.filters.isEmpty {
                        Text(model.analysis == nil ? "Measure the room first." : "No reliable narrow peak needs a cut.")
                            .foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    } else {
                        VStack(alignment: .leading, spacing: 4) {
                            ForEach(model.filters) { f in
                                Text(String(format: "%@  %.1f Hz   Q %.1f   %.1f dB", f.enabled ? "●" : "○", f.frequency, f.q, f.gainDB))
                                    .font(.callout.monospacedDigit())
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                AuditionPanel().frame(maxWidth: 380)
            }
            .frame(maxHeight: 200)
        }
        .padding(14)
    }
}

struct VerifyView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("Verify the correction").font(.title2.weight(.semibold))
                Text("Re-measure at the same position with the Auto-PEQ filters applied to the sweep. The microphone's own response cancels exactly in the difference, so this is the one result that needs no calibration.")
                    .foregroundStyle(.secondary)
                HStack {
                    Picker("Position", selection: $model.verifyPosition) {
                        ForEach(Array(model.records.enumerated()), id: \.offset) { i, r in Text(r.label).tag(i) }
                    }
                    .frame(width: 220)
                    Button("Verify with EQ Active", systemImage: "checkmark.seal") { model.verify() }
                        .buttonStyle(.borderedProminent)
                        .disabled(model.isBusy || model.solution == nil || model.filters.filter { $0.enabled }.isEmpty)
                    if model.isBusy { ProgressView().controlSize(.small) }
                }
                if model.mode != .demo {
                    Banner(symbol: "laptopcomputer", text: "Put the Mac back exactly where it was for the position you selected, and leave the system volume unchanged.", tint: .electricCyan)
                }
                if let v = model.verification {
                    HStack(spacing: 10) {
                        MetricCard(title: "Narrowband deviation", value: String(format: "%.1f → %.1f dB", v.rmsBefore, v.rmsAfter), caption: "RMS above baseline, 40–500 Hz")
                        MetricCard(title: "Improvement", value: String(format: "%.0f %%", v.improvementPercent),
                                   caption: "Measured, not predicted", tint: v.improvementPercent > 25 ? .emerald : .amber)
                        MetricCard(title: "Prediction error", value: String(format: "%.1f dB", v.predictionErrorRMS), caption: "Measured vs predicted change")
                    }
                    VerificationChartView(v: v).frame(height: 300)
                    GroupBox("Per mode") {
                        Table(v.modes) {
                            TableColumn("Mode") { m in Text(String(format: "%.0f Hz", m.frequency)).monospacedDigit() }
                            TableColumn("Before") { m in Text(String(format: "+%.1f dB", m.before)).monospacedDigit() }
                            TableColumn("After") { m in Text(String(format: "+%.1f dB", m.after)).monospacedDigit() }
                            TableColumn("Change") { m in
                                Text(String(format: "%+.1f dB", -m.improvement)).monospacedDigit()
                                    .foregroundStyle(m.improvement > 0.5 ? Color.emerald : Color.secondary)
                            }
                        }
                        .frame(height: min(CGFloat(v.modes.count) * 28 + 40, 260))
                    }
                } else {
                    ContentUnavailableView("Not verified yet", systemImage: "checkmark.seal",
                                           description: Text("Run the verification to see the measured before/after result."))
                }
            }
            .padding(20)
        }
    }
}
