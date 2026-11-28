import SwiftUI
import AppKit
import ResonanceKit

@main
struct ResonanceApp: App {
    @StateObject private var model = AppModel()
    @AppStorage("appearance") private var appearance = "dark"

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
    }

    private var scheme: ColorScheme? {
        switch appearance {
        case "light": return .light
        case "system": return nil
        default: return .dark
        }
    }

    var body: some Scene {
        WindowGroup("Resonance") {
            MainStudioView()
                .environmentObject(model)
                .preferredColorScheme(scheme)
                .frame(minWidth: 1100, minHeight: 720)
        }
        .windowToolbarStyle(.unified)
        .commands { ResonanceCommands(model: model) }

        Settings {
            SettingsView()
                .environmentObject(model)
                .preferredColorScheme(scheme)
        }
    }
}

struct ResonanceCommands: Commands {
    @ObservedObject var model: AppModel

    var body: some Commands {
        CommandGroup(replacing: .newItem) {
            Button("Measure Room") { model.measure() }
                .keyboardShortcut("r")
                .disabled(model.isBusy)
            Button("Verify Correction") { model.verify() }
                .keyboardShortcut("v", modifiers: [.command, .shift])
                .disabled(model.isBusy || model.solution == nil)
        }
        CommandGroup(after: .importExport) {
            Menu("Export PEQ Filters") {
                ForEach(ExportFormat.allCases) { f in Button(f.rawValue) { model.exportEQ(f) } }
            }
            .disabled(model.filters.isEmpty)
        }
        CommandMenu("Workflow") {
            ForEach(Array(WorkflowStep.allCases.enumerated()), id: \.element) { i, s in
                Button(s.rawValue) { model.step = s }
                    .keyboardShortcut(KeyEquivalent(Character("\(i + 1)")), modifiers: .command)
            }
            Divider()
            Button(model.auditionRunning ? "Stop Audition" : "Start Audition") { model.toggleAudition() }
                .keyboardShortcut("p", modifiers: [.command, .option])
            Button("Toggle A/B (Raw ↔ Corrected)") { model.setAuditionCorrected(!model.auditionCorrected) }
                .keyboardShortcut("b", modifiers: [.command, .option])
        }
    }
}
