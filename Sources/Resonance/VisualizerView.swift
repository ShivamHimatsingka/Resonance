import SwiftUI
import simd
import ResonanceKit

/// The room visualizer: materials palette, live wave simulation, predicted reverb and "hear this room".
struct VisualizerView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        HStack(alignment: .top, spacing: 0) {
            VisualizerSidePanel()
                .frame(width: 310)
            Divider()
            WaveSimView()
                .padding(14)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

struct VisualizerSidePanel: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.undoManager) private var undo

    private let materials: [SimTool] = [.panel, .bassTrap, .curtain, .sofa, .window, .desk]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                GroupBox("1 · Position") {
                    HStack {
                        toolButton(.moveSpeakers, "Move Speakers", "hifispeaker.2")
                        toolButton(.moveListener, "Move Listener", "laptopcomputer")
                    }
                }
                GroupBox("2 · Add materials (pick one, then click the room)") {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(materials) { t in materialRow(t) }
                        if model.tool == .panel {
                            Picker("Panel thickness", selection: $model.materialThickness) {
                                Text("5 cm").tag(0.05); Text("10 cm").tag(0.10); Text("15 cm").tag(0.15); Text("20 cm").tag(0.20)
                            }
                            .pickerStyle(.segmented)
                            .accessibilityLabel("Acoustic panel thickness")
                            Text("Thicker panels absorb lower frequencies.").font(.caption2).foregroundStyle(.secondary)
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

    private func toolButton(_ t: SimTool, _ title: String, _ symbol: String) -> some View {
        Button { model.tool = t } label: { Label(title, systemImage: symbol).frame(maxWidth: .infinity) }
            .buttonStyle(.bordered)
            .tint(model.tool == t ? Color.electricCyan : nil)
            .accessibilityAddTraits(model.tool == t ? .isSelected : [])
    }

    private func materialRow(_ t: SimTool) -> some View {
        let kind = t.itemKind ?? .acousticPanel
        return Button { model.tool = t } label: {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: t.symbol).frame(width: 20).foregroundStyle(model.tool == t ? Color.electricCyan : .secondary)
                VStack(alignment: .leading, spacing: 1) {
                    HStack {
                        Text(kind.title).font(.callout.weight(.medium))
                        Spacer()
                        Text(String(format: "α %.2f", kind.nominalAlpha)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    Text(kind.blurb).font(.caption2).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(6)
            .background(model.tool == t ? Color.electricCyan.opacity(0.15) : Color.clear, in: RoundedRectangle(cornerRadius: 8))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(kind.title), absorption \(String(format: "%.2f", kind.nominalAlpha)). \(kind.blurb)")
        .accessibilityAddTraits(model.tool == t ? .isSelected : [])
    }

    private var rt60Box: some View {
        let p = model.predictedRT60
        let measured = model.analysis?.reverb.midBandRT60 != nil
        return GroupBox("3 · Estimated reverberation (mid band)") {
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
                Text(measured ? "Starts from your measured RT60. Target for a listening room: 0.25–0.5 s." : "No measured RT60 yet: starting from a typical room. Measure for a real baseline.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    private var hearBox: some View {
        GroupBox("4 · Hear this room") {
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
                Text("Plays music as it would sound at the listener (laptop icon) from the two speakers. Switch while it plays. Uses your measured reverb and a physical model; treat it as a guide, not a measurement.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }
}
