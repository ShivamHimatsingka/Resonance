import SwiftUI
import ResonanceKit

struct MainStudioView: View {
    @EnvironmentObject var model: AppModel
    @SceneStorage("showInspectorV2") private var showInspector = false
    @SceneStorage("workflowStep") private var storedStep = WorkflowStep.setup.rawValue

    var body: some View {
        NavigationSplitView {
            SidebarView()
                .navigationSplitViewColumnWidth(min: 190, ideal: 230, max: 300)
        } detail: {
            Group {
                switch model.step {
                case .setup: SetupView()
                case .measure: MeasureView()
                case .results: ResultsView()
                case .fix: FixView()
                case .verify: VerifyView()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .navigationTitle("Resonance")
            .navigationSubtitle(model.step.rawValue)
        }
        .inspector(isPresented: $showInspector) {
            InspectorView()
                .inspectorColumnWidth(min: 340, ideal: 440, max: 620)
        }
        .toolbar { StudioToolbar(showInspector: $showInspector) }
        .onAppear { if let s = WorkflowStep(rawValue: storedStep) { model.step = s } }
        .onChange(of: model.step) { _, new in storedStep = new.rawValue; model.refreshIfNeeded() }
        .alert("Resonance", isPresented: Binding(get: { model.errorMessage != nil }, set: { if !$0 { model.errorMessage = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(model.errorMessage ?? "") }
    }
}

struct SidebarView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        List(selection: Binding<WorkflowStep?>(get: { model.step }, set: { if let s = $0 { model.step = s } })) {
            Section("Workflow") {
                ForEach(WorkflowStep.allCases) { s in
                    Label(s.rawValue, systemImage: s.symbol)
                        .tag(s)
                        .badge(badge(for: s))
                        .accessibilityLabel("\(s.rawValue) step")
                }
            }
            Section("Positions") {
                if model.records.isEmpty {
                    Text("No measurements yet").foregroundStyle(.secondary)
                }
                ForEach(Array(model.records.enumerated()), id: \.element.id) { i, r in
                    HStack {
                        Image(systemName: r.linearity?.flagged == true ? "exclamationmark.triangle.fill" : "mappin.circle.fill")
                            .foregroundStyle(r.linearity?.flagged == true ? Color.amber : Color.electricCyan)
                        VStack(alignment: .leading, spacing: 0) {
                            Text(r.label)
                            Text(r.source).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                        }
                    }
                    .contextMenu {
                        Button("Remove Position", role: .destructive) { model.removeRecord(at: i) }
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityLabel("\(r.label), \(r.source)")
                }
            }
            Section("Room") {
                Text("\(model.formatLength(model.room.length)) × \(model.formatLength(model.room.width)) × \(model.formatLength(model.room.height))")
                    .font(.callout.monospacedDigit())
                Text(String(format: "Volume %.0f m³", model.room.volume)).font(.caption).foregroundStyle(.secondary)
            }
        }
        .listStyle(.sidebar)
    }

    private func badge(for s: WorkflowStep) -> Int {
        switch s {
        case .measure: return model.records.count
        case .results: return model.analysis?.modes.count ?? 0
        case .fix: return model.filters.filter { $0.enabled }.count
        default: return 0
        }
    }
}

struct StudioToolbar: ToolbarContent {
    @EnvironmentObject var model: AppModel
    @Binding var showInspector: Bool

    var body: some ToolbarContent {
        ToolbarItem(placement: .principal) {
            HStack(spacing: 10) {
                if model.isBusy {
                    ProgressView().controlSize(.small)
                    ProgressView(value: model.progress > 0 ? model.progress : nil).frame(width: 90)
                }
                Text(model.statusText).font(.callout).foregroundStyle(.secondary).lineLimit(1)
                if model.isBusy { LevelMeter(levelDB: model.inputLevelDB).frame(width: 70) }
            }
            .frame(minWidth: 120)
        }
        ToolbarItemGroup(placement: .primaryAction) {
            if model.isBusy {
                Button("Cancel", systemImage: "xmark.circle") { model.cancel() }
                    .help("Cancel the running measurement")
            } else {
                Button {
                    model.measure()
                } label: {
                    Label(model.clapTrigger && model.mode != .demo ? "Listen for Clap" : "Measure Room (\(Int(model.sweepSeconds)) s Sweep)",
                          systemImage: "waveform.badge.mic")
                }
                .buttonStyle(.borderedProminent)
                .help("Play a sweep through the selected speakers and record the room with the built-in microphone (⌘R)")
                .accessibilityHint("Starts a room measurement")
            }
            Toggle(isOn: $model.clapTrigger) { Label("Clap Trigger", systemImage: "hands.clap") }
                .toggleStyle(.button)
                .help("Use a hand clap instead of a sweep. Good for RT60 and reflections only: never used for EQ.")
                .disabled(model.isBusy || model.mode == .demo)
            Menu {
                Button("Off: use real measurement") { model.applyPreset(nil) }
                Divider()
                ForEach(VirtualRoom.presets, id: \.name) { p in
                    Button(p.name) { model.applyPreset(p) }
                }
            } label: {
                Label(model.mode == .demo ? model.demoRoom.name : "Simulate Virtual Room", systemImage: "cube.transparent")
            }
            .help("Run the whole pipeline on a synthetic room: no noise needed")
            HealthBadge()
            Menu {
                ForEach(ExportFormat.allCases) { f in Button(f.rawValue) { model.exportEQ(f) } }
            } label: { Label("Export PEQ Filters", systemImage: "square.and.arrow.up") }
            .disabled(model.filters.filter { $0.enabled }.isEmpty)
            .help("Export the Auto-PEQ filters as a text file (⌘E in menu)")
            Button { showInspector.toggle() } label: { Label("Inspector", systemImage: "sidebar.right") }
                .help("Show or hide the diagnostics inspector")
        }
    }
}

struct SettingsView: View {
    @EnvironmentObject var model: AppModel
    @AppStorage("appearance") private var appearance = "dark"

    var body: some View {
        Form {
            Picker("Appearance", selection: $appearance) {
                Text("Dark (studio)").tag("dark")
                Text("Light").tag("light")
                Text("Match system").tag("system")
            }
            Picker("Units", selection: model.$useFeet) {
                Text("Metres").tag(false)
                Text("Feet").tag(true)
            }
            Picker("Default sweep length", selection: model.$sweepSeconds) {
                Text("5 seconds").tag(5.0)
                Text("10 seconds (recommended)").tag(10.0)
            }
            Toggle("Linearity check (second, quieter sweep)", isOn: model.$linearityCheck)
            Picker("Wave simulation grid", selection: model.$simGrid) {
                Text("256 × 256").tag(256)
                Text("384 × 384 (needs relaunch)").tag(384)
            }
        }
        .formStyle(.grouped)
        .frame(width: 460)
        .padding()
    }
}
