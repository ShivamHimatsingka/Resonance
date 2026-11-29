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

/// Live 3-D room simulation seen as a slice (top or side), with draggable speakers/listener and materials.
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
                controlBar(sim)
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
                .aspectRatio(model.sliceMode == .top ? model.scene.length / model.scene.width : model.scene.length / model.scene.height, contentMode: .fit)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Room acoustic simulation, \(model.sliceMode == .top ? "top-down" : "side") slice")
                .accessibilityValue(accessibilitySummary)
                .accessibilityAddTraits(.allowsDirectInteraction)
                legend(sim)
            }
            .onAppear {
                if reduceMotion {
                    model.displayMode = .levelMap
                    if model.excitedMode == nil { model.exciteMode(model.analysis?.modes.first?.frequency ?? 100) }
                }
            }
        } else {
            ContentUnavailableView("Metal is not available", systemImage: "cpu", description: Text("The room simulator needs a Metal-capable GPU."))
        }
    }

    private var accessibilitySummary: String {
        let items = model.scene.items.count
        let tone = model.excitedMode.map { String(format: "Exciting %.0f hertz.", $0) } ?? "Showing pulses."
        return "\(items) treatment item\(items == 1 ? "" : "s") placed. \(tone) Listener at \(model.formatLength(model.scene.listener.x)) from the front wall."
    }

    // MARK: Controls and legend

    private func controlBar(_ sim: WaveSimulationController) -> some View {
        HStack(spacing: 12) {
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
                Label(model.excitedMode.map { String(format: "%.0f Hz tone", $0) } ?? "Pulses", systemImage: "waveform.path.ecg")
            }
            .menuStyle(.borderlessButton).fixedSize()
            .help("Drive the speakers with a pulse, or with a steady tone at a room-mode frequency to see where sound piles up and cancels")
            Toggle("Reflection paths", isOn: $model.showRays).toggleStyle(.checkbox).fixedSize()
            Spacer(minLength: 0)
            Text("Speed").font(.caption)
            Slider(value: $model.stepsPerFrame, in: 20...200).frame(width: 80)
                .accessibilityLabel("Simulation speed")
            Text(String(format: "×%.2f real time", sim.timeScale)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
        .font(.caption)
    }

    private func legend(_ sim: WaveSimulationController) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            if model.displayMode == .levelMap {
                HStack(spacing: 8) {
                    Text("quiet (−40 dB)").font(.caption2).foregroundStyle(.secondary)
                    LinearGradient(colors: [Color.obsidian, Color(red: 0.1, green: 0.25, blue: 0.95), Color.electricCyan, Color.amber, Color.crimson],
                                   startPoint: .leading, endPoint: .trailing)
                        .frame(height: 8).clipShape(Capsule())
                    Text("loudest spot").font(.caption2).foregroundStyle(.secondary)
                }
                .accessibilityHidden(true)
                Text("Sound level of the steady tone across the room. Red = pressure antinodes where bass builds up; dark = nulls.")
                    .font(.caption2).foregroundStyle(.secondary)
            } else {
                HStack(spacing: 8) {
                    Text("rarefaction").font(.caption2).foregroundStyle(.secondary)
                    LinearGradient(colors: [Color.electricCyan, Color(red: 0.1, green: 0.25, blue: 0.95), Color.obsidian, Color.amber, Color.crimson],
                                   startPoint: .leading, endPoint: .trailing)
                        .frame(height: 8).clipShape(Capsule())
                    Text("compression").font(.caption2).foregroundStyle(.secondary)
                }
                .accessibilityHidden(true)
            }
            Text(String(format: "3-D acoustic model, %.1f cm grid, valid below ≈ %.0f Hz. Walls absorb like your measured room; materials use a physical absorber model. Speakers and listener are %@ high.",
                        model.simGridDX * 100, model.simMaxFrequency, model.formatLength(model.scene.speakerHeight)))
                .font(.caption2).foregroundStyle(.secondary)
        }
    }

    // MARK: Gestures

    private func plane(_ p: SIMD3<Double>) -> SIMD2<Double> { model.sliceMode == .top ? SIMD2(p.x, p.y) : SIMD2(p.x, p.z) }

    private func speaker3D(_ i: Int) -> SIMD3<Double> { SIMD3(model.scene.speakers[i].x, model.scene.speakers[i].y, model.scene.speakerHeight) }
    private var listener3D: SIMD3<Double> { SIMD3(model.scene.listener.x, model.scene.listener.y, model.scene.listenerHeight) }

    private func drag(_ sim: WaveSimulationController, size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                let p = roomPoint(value.location, size, sim)
                if dragStart == nil {
                    dragStart = value.startLocation
                    let sp = roomPoint(value.startLocation, size, sim)
                    switch model.tool {
                    case .moveSpeakers:
                        let nearest = model.scene.speakers.indices.min { simd_distance(plane(speaker3D($0)), sp) < simd_distance(plane(speaker3D($1)), sp) }
                        if let n = nearest, simd_distance(plane(speaker3D(n)), sp) < 0.8 { dragTarget = .speaker(n) }
                    case .moveListener:
                        if simd_distance(plane(listener3D), sp) < 0.8 { dragTarget = .listener }
                    default: break
                    }
                }
                switch dragTarget {
                case .speaker(let i):
                    if model.sliceMode == .top { model.scene.speakers[i] = model.scene.clamped(p) }
                    else {
                        model.scene.speakers[i].x = min(max(p.x, 0.15), model.scene.length - 0.15)
                        model.scene.speakerHeight = min(max(p.y, 0.15), model.scene.height - 0.15)
                    }
                case .listener:
                    if model.sliceMode == .top { model.scene.listener = model.scene.clamped(p) }
                    else {
                        model.scene.listener.x = min(max(p.x, 0.15), model.scene.length - 0.15)
                        model.scene.listenerHeight = min(max(p.y, 0.15), model.scene.height - 0.15)
                    }
                case nil: break
                }
            }
            .onEnded { value in
                defer { dragTarget = nil; dragStart = nil }
                let moved = hypot(value.location.x - value.startLocation.x, value.location.y - value.startLocation.y)
                if dragTarget != nil { sim.resetField(); return }
                if moved < 6, model.sliceMode == .top, let kind = model.tool.itemKind {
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
        let slice = sim.slicePosition
        let top = model.sliceMode == .top

        // Nodal planes of the excited mode, when it matches a predicted mode.
        if let f = model.excitedMode,
           let m = RoomModeCalculator.predictedModes(room: model.room).first(where: { abs($0.frequency - f) < 2 }) {
            var path = Path()
            if m.nx > 0 { for k in 0..<m.nx {
                let x = (Double(k) + 0.5) * scene.length / Double(m.nx)
                path.move(to: pt(top ? SIMD2(x, 0) : SIMD2(x, 0))); path.addLine(to: pt(top ? SIMD2(x, scene.width) : SIMD2(x, scene.height)))
            } }
            if top, m.ny > 0 { for k in 0..<m.ny {
                let y = (Double(k) + 0.5) * scene.width / Double(m.ny)
                path.move(to: pt(SIMD2(0, y))); path.addLine(to: pt(SIMD2(scene.length, y)))
            } }
            if !top, m.nz > 0 { for k in 0..<m.nz {
                let z = (Double(k) + 0.5) * scene.height / Double(m.nz)
                path.move(to: pt(SIMD2(0, z))); path.addLine(to: pt(SIMD2(scene.length, z)))
            } }
            ctx.stroke(path, with: .color(.white.opacity(0.35)), style: StrokeStyle(lineWidth: 1, dash: [5, 5]))
            ctx.draw(Text("predicted nodes: \(m.kind.rawValue.lowercased()) \(m.label)").font(.caption2).foregroundStyle(.white.opacity(0.75)),
                     at: CGPoint(x: size.width / 2, y: size.height - 10))
        }

        // Reflection paths (top view only: the plan is where first reflections are placed).
        if model.showRays && top {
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

        // Treatment outlines for the items the slice plane cuts through.
        for item in scene.items {
            let inPlane = top ? (item.z0 <= slice && slice <= item.z1)
                              : (slice >= item.center.y - item.size.y / 2 - 0.05 && slice <= item.center.y + item.size.y / 2 + 0.05)
            let a: SIMD2<Double>, b: SIMD2<Double>
            if top {
                a = SIMD2(item.center.x - item.size.x / 2, item.center.y - item.size.y / 2)
                b = SIMD2(item.center.x + item.size.x / 2, item.center.y + item.size.y / 2)
            } else {
                a = SIMD2(item.center.x - item.size.x / 2, item.z0); b = SIMD2(item.center.x + item.size.x / 2, item.z1)
            }
            let pa = pt(a), pb = pt(b)
            let rect = CGRect(x: min(pa.x, pb.x), y: min(pa.y, pb.y), width: abs(pb.x - pa.x), height: abs(pb.y - pa.y))
            let style = StrokeStyle(lineWidth: 0.9, dash: inPlane ? [] : [3, 3])
            ctx.stroke(Path(roundedRect: rect.insetBy(dx: -1, dy: -1), cornerRadius: 2), with: .color(.white.opacity(inPlane ? 0.6 : 0.25)), style: style)
            if inPlane {
                ctx.draw(Text(item.kind.title).font(.system(size: 8)).foregroundStyle(.white.opacity(0.85)), at: CGPoint(x: rect.midX, y: rect.midY))
            }
        }

        // Speakers and listener (faded when they are not in the slice plane).
        func marker(_ p3: SIMD3<Double>, _ symbol: String, _ fill: Color, _ labelColor: Color) {
            let inPlane = top ? abs(p3.z - slice) < 0.45 : abs(p3.y - slice) < 0.5
            let c = pt(plane(p3))
            let r: CGFloat = 9
            ctx.fill(Path(ellipseIn: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r)), with: .color(fill.opacity(inPlane ? 1 : 0.35)))
            ctx.draw(Text(symbol).font(.system(size: 10, weight: .bold)).foregroundStyle(labelColor), at: c)
        }
        for i in scene.speakers.indices { marker(speaker3D(i), i == 0 ? "L" : "R", Color.electricCyan, Color.obsidian) }
        let lc = pt(plane(listener3D))
        let inPlane = top ? abs(scene.listenerHeight - slice) < 0.45 : abs(scene.listener.y - slice) < 0.5
        ctx.fill(Path(ellipseIn: CGRect(x: lc.x - 10, y: lc.y - 10, width: 20, height: 20)), with: .color(.white.opacity(inPlane ? 1 : 0.35)))
        ctx.draw(Text(Image(systemName: "laptopcomputer")).font(.system(size: 11)).foregroundStyle(Color.obsidian), at: lc)
    }
}
