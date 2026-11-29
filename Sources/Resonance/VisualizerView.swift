import SwiftUI
import simd
import ResonanceKit

/// The room visualizer: view controls, materials with real absorption curves, live 3-D simulation,
/// the simulated bass response at the listener, predicted reverb and "hear this room".
struct VisualizerView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        HStack(alignment: .top, spacing: 0) {
            VisualizerSidePanel()
                .frame(width: 330)
            Divider()
            VStack(spacing: 10) {
                WaveSimView()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                GroupBox("Bass response at the listener: simulated room vs your measurement") {
                    SimResponseChartView(current: model.simCurrent, treated: model.simTreated, measured: model.analysis?.response,
                                         computing: model.simComputing, hasMaterials: !model.scene.items.isEmpty)
                        .frame(height: 170)
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .onAppear { if model.simCurrent == nil { model.scheduleSimResponse(delay: 0.2) } }
    }
}

struct AbsorptionBars: View {
    let kind: SimItemKind
    let thickness: Double
    private let freqs: [Double] = [125, 250, 500, 1000, 2000, 4000]

    var body: some View {
        HStack(alignment: .bottom, spacing: 3) {
            ForEach(freqs, id: \.self) { f in
                let a = kind.absorption(at: f, thickness: thickness)
                VStack(spacing: 1) {
                    ZStack(alignment: .bottom) {
                        Capsule().fill(.quaternary).frame(width: 7, height: 22)
                        Capsule().fill(Color.emerald.opacity(0.4 + 0.6 * a)).frame(width: 7, height: max(2, 22 * a))
                    }
                    Text(f >= 1000 ? "\(Int(f / 1000))k" : "\(Int(f))").font(.system(size: 7)).foregroundStyle(.secondary)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Absorption by frequency")
        .accessibilityValue(freqs.map { String(format: "%.0f hertz %.0f percent", $0, 100 * kind.absorption(at: $0, thickness: thickness)) }.joined(separator: ", "))
    }
}

struct VisualizerSidePanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.undoManager) private var undo

    private let materials: [SimTool] = [.panel, .bassTrap, .cloud, .curtain, .sofa, .window, .desk]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                viewBox
                GroupBox("2 · Position") {
                    HStack {
                        toolButton(.moveSpeakers, "Speakers", "hifispeaker.2")
                        toolButton(.moveListener, "Listener", "laptopcomputer")
                    }
                    Text("Drag in the room. In the side view you also set their height.").font(.caption2).foregroundStyle(.secondary)
                }
                GroupBox("3 · Add materials: pick one, then click the room (top view)") {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(materials) { t in materialRow(t) }
                        if model.tool == .panel {
                            Picker("Panel thickness", selection: $model.materialThickness) {
                                Text("5 cm").tag(0.05); Text("10 cm").tag(0.10); Text("15 cm").tag(0.15); Text("20 cm").tag(0.20)
                            }
                            .pickerStyle(.segmented)
                            .accessibilityLabel("Acoustic panel thickness")
                        }
                        if model.tool == .bassTrap {
                            Picker("Bass trap size", selection: $model.trapLeg) {
                                Text("50 cm").tag(0.5); Text("70 cm").tag(0.7); Text("90 cm").tag(0.9)
                            }
                            .pickerStyle(.segmented)
                            .accessibilityLabel("Bass trap size")
                        }
                        if model.sliceMode == .side {
                            Text("Switch to Top view to place materials.").font(.caption2).foregroundStyle(Color.amber)
                        }
                        HStack {
                            Button("Undo Last", systemImage: "arrow.uturn.backward") { undo?.undo() }.controlSize(.small).disabled(undo?.canUndo != true)
                            Button("Clear All", systemImage: "trash") { model.clearTreatments(undo: undo) }.controlSize(.small).disabled(model.scene.items.isEmpty)
                        }
                    }
                }
                rt60Box
                hearBox
                GroupBox("Room size") {
                    VStack(spacing: 6) {
                        LengthField(title: "Length", meters: Binding(get: { model.room.length }, set: { model.room.length = $0 }), useFeet: model.useFeet)
                        LengthField(title: "Width", meters: Binding(get: { model.room.width }, set: { model.room.width = $0 }), useFeet: model.useFeet)
                        LengthField(title: "Height", meters: Binding(get: { model.room.height }, set: { model.room.height = $0 }), useFeet: model.useFeet)
                    }
                }
            }
            .padding(12)
        }
    }

    private var viewBox: some View {
        GroupBox("1 · View") {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Slice", selection: $model.sliceMode) {
                    Text("Top (floor plan)").tag(WaveSliceMode.top)
                    Text("Side (cross-section)").tag(WaveSliceMode.side)
                }
                .pickerStyle(.segmented)
                .accessibilityLabel("Slice orientation")
                HStack {
                    Text(model.sliceMode == .top ? "Height" : "Position").font(.caption)
                    Slider(value: $model.sliceFraction, in: 0.02...0.98)
                        .accessibilityLabel(model.sliceMode == .top ? "Slice height" : "Slice position")
                    Text(model.formatLength(model.sliceMode == .top ? model.sliceFraction * model.scene.height : model.sliceFraction * model.scene.width))
                        .font(.caption.monospacedDigit()).frame(width: 56, alignment: .trailing)
                }
                Picker("Show", selection: $model.displayMode) {
                    Text("Waves").tag(WaveDisplayMode.live)
                    Text("Sound level").tag(WaveDisplayMode.levelMap)
                }
                .pickerStyle(.segmented)
                .accessibilityLabel("Display mode")
                Text("Sound level + a steady tone shows where bass piles up (red) or cancels (dark) in the room. Pick a tone from the menu above the room.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    private func toolButton(_ t: SimTool, _ title: String, _ symbol: String) -> some View {
        Button { model.tool = t } label: { Label(title, systemImage: symbol).frame(maxWidth: .infinity) }
            .buttonStyle(.bordered)
            .tint(model.tool == t ? Color.electricCyan : nil)
            .accessibilityAddTraits(model.tool == t ? .isSelected : [])
    }

    private func materialRow(_ t: SimTool) -> some View {
        let kind = t.itemKind ?? .acousticPanel
        let thickness = kind == .acousticPanel ? model.materialThickness : (kind == .bassTrap ? model.trapLeg : kind.defaultThickness)
        return Button { model.tool = t } label: {
            HStack(alignment: .center, spacing: 8) {
                Image(systemName: t.symbol).frame(width: 18).foregroundStyle(model.tool == t ? Color.electricCyan : .secondary)
                VStack(alignment: .leading, spacing: 2) {
                    Text(kind.title).font(.callout.weight(.medium))
                    Text(kind.blurb).font(.caption2).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
                AbsorptionBars(kind: kind, thickness: thickness)
            }
            .padding(6)
            .background(model.tool == t ? Color.electricCyan.opacity(0.15) : Color.clear, in: RoundedRectangle(cornerRadius: 8))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(kind.title). \(kind.blurb)")
        .accessibilityAddTraits(model.tool == t ? .isSelected : [])
    }

    private var rt60Box: some View {
        let p = model.predictedRT60
        let measured = model.analysis?.reverb.midBandRT60 != nil
        return GroupBox("4 · Estimated reverberation (mid band)") {
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline) {
                    Text(String(format: "%.2f s", p.before)).font(.title3.monospacedDigit())
                    Image(systemName: "arrow.right").foregroundStyle(.secondary)
                    Text(String(format: "%.2f s", p.after)).font(.title3.weight(.semibold).monospacedDigit())
                        .foregroundStyle(p.after < p.before - 0.01 ? Color.emerald : .primary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Estimated reverberation time")
                .accessibilityValue(String(format: "%.2f seconds now, %.2f seconds with your materials", p.before, p.after))
                Text(measured ? "Starts from your measured RT60 (target 0.25–0.5 s). The simulation's walls use the same absorption." : "No measured RT60 yet: starting from a typical room (walls α 0.12). Measure for a real baseline.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    private var hearBox: some View {
        GroupBox("5 · Hear this room") {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Compare", selection: Binding(get: { model.roomSimTreated }, set: { model.setRoomSimTreated($0) })) {
                    Text("Current room").tag(false)
                    Text("With materials").tag(true)
                }
                .pickerStyle(.segmented)
                .accessibilityLabel("Compare current room and room with materials")
                HStack {
                    Button(model.roomSimPlaying ? (model.roomSimStale ? "Update & Play" : "Restart") : "Render & Play",
                           systemImage: "play.fill") { model.playRoomSim() }
                        .buttonStyle(.borderedProminent)
                        .disabled(model.roomSimRendering)
                    Button("Stop", systemImage: "stop.fill") { model.stopRoomSim() }.disabled(!model.roomSimPlaying)
                    if model.roomSimRendering { ProgressView().controlSize(.small) }
                }
                if model.roomSimStale { Text("The room changed: press Update & Play to hear the new version.").font(.caption2).foregroundStyle(Color.amber) }
                Text("Plays music as heard at the listener from the two speakers. Switch while it plays. A physical model, a guide rather than a measurement.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }
}
