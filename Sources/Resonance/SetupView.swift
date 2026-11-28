import SwiftUI
import ResonanceKit

struct SetupView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        Form {
            Section {
                Banner(symbol: "info.circle",
                       text: "Resonance measures with the Mac's built-in microphone, so overall tonal balance and absolute levels are not trusted. It finds narrow room-mode peaks, reverberation and reflections, then proves every correction by re-measuring.",
                       tint: .electricCyan)
            }
            Section("Room") {
                LengthField(title: "Length", meters: lengthBinding, useFeet: model.useFeet)
                LengthField(title: "Width", meters: widthBinding, useFeet: model.useFeet)
                LengthField(title: "Height", meters: heightBinding, useFeet: model.useFeet)
                Toggle("Use feet", isOn: model.$useFeet)
                Text("Type a size and press Return, or use the arrows. You can also let Resonance estimate it from a measurement.")
                    .font(.caption).foregroundStyle(.secondary)
                HStack {
                    Button("Estimate Size from Measurement", systemImage: "ruler") { model.estimateRoomSize() }
                        .disabled(model.analysis == nil)
                        .help("Finds the room size whose bass modes best explain the peaks that were measured")
                    if model.analysis == nil { Text("Measure first").font(.caption).foregroundStyle(.secondary) }
                }
                if let e = model.roomEstimate {
                    Banner(symbol: "ruler", text: String(format: "Estimated %@ × %@ × %@ (%@ confidence, %d of %d peaks explained). Width and height can be swapped by this method: check them.",
                                                          model.formatLength(e.dimensions.length), model.formatLength(e.dimensions.width), model.formatLength(e.dimensions.height),
                                                          e.confidence.rawValue.lowercased(), e.matchedPeaks, e.totalPeaks), tint: .electricCyan)
                    Button("Use This Size", systemImage: "checkmark") { model.applyRoomEstimate() }.buttonStyle(.borderedProminent)
                }
                if let m = model.estimateMessage { Text(m).font(.callout).foregroundStyle(Color.amber) }
            }
            Section("Speakers & microphone") {
                Picker("Play sweep through", selection: $model.selectedOutputUID) {
                    ForEach(model.outputDevices) { d in
                        Text(d.name + (d.isBuiltIn ? " (built-in)" : "")).tag(d.uid)
                    }
                }
                .accessibilityLabel("Output device for the measurement sweep")
                LabeledContent("Microphone") {
                    if let mic = model.builtInMic {
                        Label(mic.name, systemImage: "mic.fill").foregroundStyle(Color.emerald)
                    } else {
                        Label("No built-in microphone found", systemImage: "mic.slash").foregroundStyle(Color.crimson)
                    }
                }
                if model.usingBuiltInSpeakers {
                    Banner(symbol: "exclamationmark.triangle.fill",
                           text: "Laptop speakers cannot produce bass below roughly 150 Hz, so room modes cannot be measured with them. Reverberation and reflections still work. Connect external speakers for a full measurement.")
                }
                HStack {
                    Button("Refresh Devices", systemImage: "arrow.clockwise") { model.refreshDevices() }
                    Button(model.micTesting ? "Listening…" : "Test Microphone (4 s)", systemImage: "mic") { model.testMicrophone() }
                        .disabled(model.micTesting || model.isBusy || model.builtInMic == nil)
                        .help("Makes some noise (talk or clap) and confirm the level meter moves")
                }
                if model.micTesting || model.micTestResult != nil {
                    LevelMeter(levelDB: model.inputLevelDB)
                    if let r = model.micTestResult { Text(r).font(.callout).foregroundStyle(.secondary) }
                }
            }
            Section("Measurement") {
                Picker("Sweep length", selection: model.$sweepSeconds) {
                    Text("5 s").tag(5.0)
                    Text("10 s (best bass accuracy)").tag(10.0)
                }
                .pickerStyle(.segmented)
                LabeledContent("Sweep level") {
                    HStack {
                        Slider(value: $model.outputLevelDB, in: -30...(-3)).frame(width: 180)
                            .accessibilityLabel("Sweep level")
                            .accessibilityValue(String(format: "%.0f decibels full scale", model.outputLevelDB))
                        Text(String(format: "%.0f dBFS", model.outputLevelDB)).monospacedDigit().frame(width: 70, alignment: .trailing)
                    }
                }
                Toggle("Linearity check (second, quieter sweep)", isOn: model.$linearityCheck)
                    .help("Detects microphone AGC or limiting by comparing sweeps 12 dB apart")
                Text("Set your system volume so the sweep is clearly audible but comfortable, then keep it unchanged. Use 3 to 5 positions around the listening spot for the most reliable EQ.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            Section("Virtual room (no noise needed)") {
                Picker("Preset", selection: Binding(get: { model.mode == .demo ? model.demoRoom.name : "" }, set: { name in
                    model.applyPreset(VirtualRoom.presets.first { $0.name == name })
                })) {
                    Text("Off").tag("")
                    ForEach(VirtualRoom.presets, id: \.name) { Text($0.name).tag($0.name) }
                }
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
    }

    private var lengthBinding: Binding<Double> { Binding(get: { model.room.length }, set: { model.room.length = $0 }) }
    private var widthBinding: Binding<Double> { Binding(get: { model.room.width }, set: { model.room.width = $0 }) }
    private var heightBinding: Binding<Double> { Binding(get: { model.room.height }, set: { model.room.height = $0 }) }
}

struct MeasureView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        ScrollView {
            VStack(spacing: 22) {
                VStack(spacing: 10) {
                    Image(systemName: model.isBusy ? "waveform" : "waveform.badge.mic")
                        .font(.system(size: 54))
                        .foregroundStyle(Color.electricCyan)
                    Text(model.isBusy ? model.statusText : "Place the Mac at your listening position, at ear height")
                        .font(.title3.weight(.semibold))
                    Text(model.mode == .demo
                         ? "Virtual room: “\(model.demoRoom.name)”. No sound will be played."
                         : "Keep the room quiet. A sweep plays through “\(model.selectedOutput?.name ?? "the output device")” and the built-in mic records it.")
                        .foregroundStyle(.secondary).multilineTextAlignment(.center)
                    LevelMeter(levelDB: model.inputLevelDB).frame(maxWidth: 360)
                    if model.isBusy { ProgressView(value: model.progress).frame(maxWidth: 360) }
                    HStack {
                        Button(model.isBusy ? "Cancel" : "Measure Room", systemImage: model.isBusy ? "xmark" : "play.fill") {
                            model.isBusy ? model.cancel() : model.measure()
                        }
                        .buttonStyle(.borderedProminent).controlSize(.large)
                    }
                }
                .frame(maxWidth: .infinity)
                .padding(24)
                .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 16))

                if model.usingBuiltInSpeakers && model.mode != .demo {
                    Banner(symbol: "exclamationmark.triangle.fill", text: "Built-in speakers selected: bass modes below ~150 Hz will be marked unreliable. Pick external speakers in Setup for a full measurement.")
                }
                GroupBox("Recorded positions") {
                    if model.records.isEmpty {
                        Text("Measure at 3–5 spots around where you sit; Resonance power-averages them so the EQ does not chase one position's peaks and nulls.")
                            .foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                    } else {
                        ForEach(Array(model.records.enumerated()), id: \.element.id) { _, r in
                            RecordRow(record: r)
                            Divider()
                        }
                    }
                }
                if !model.records.isEmpty {
                    Button("Clear All Measurements", role: .destructive) { model.clearMeasurements() }
                }
            }
            .padding(24)
            .frame(maxWidth: 720)
            .frame(maxWidth: .infinity)
        }
    }
}

struct RecordRow: View {
    let record: MeasurementRecord

    var body: some View {
        let worst = record.bandSNR.filter { $0.centerFrequency <= 500 }.map { $0.snrDB }.min()
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading) {
                Text(record.label).font(.headline)
                Text(record.source).font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            if let l = record.linearity {
                Label(l.flagged ? String(format: "Non-linear (%.1f dB)", l.maxDeviationDB) : String(format: "Linear (±%.1f dB)", l.maxDeviationDB),
                      systemImage: l.flagged ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                    .foregroundStyle(l.flagged ? Color.amber : Color.emerald).font(.caption)
                    .help(l.flagged ? "The mic or system may be applying AGC/compression. Bass results are less trustworthy." : "Two sweeps 12 dB apart agree: the chain behaves linearly.")
            }
            if let worst {
                Label(String(format: "Worst bass SNR %.0f dB", worst), systemImage: "waveform.path")
                    .font(.caption).foregroundStyle(worst >= 20 ? Color.emerald : Color.amber)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
