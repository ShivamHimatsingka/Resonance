import SwiftUI
import AppKit
import ResonanceKit

@main
struct ResonanceApp: App {
    @StateObject private var model = AppModel()
    @AppStorage("appearance") private var appearance = "dark"

    /// Held for the life of the app: background measurements must not be throttled by App Nap
    /// (a napping app resumes its main actor many seconds late, which looks like a hang).
    private static let activity = ProcessInfo.processInfo.beginActivity(
        options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical],
        reason: "Room measurement and real-time audio")

    init() {
        _ = ResonanceApp.activity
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
        .defaultSize(width: 1440, height: 900)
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
                .keyboardShortcut("r", modifiers: [.command, .shift])
                .disabled(model.isBusy || model.solution == nil)
        }
        CommandGroup(after: .importExport) {
            Menu("Export PEQ Filters") {
                ForEach(ExportFormat.allCases) { f in Button(f.rawValue) { model.exportEQ(f) } }
            }
            .disabled(model.filters.isEmpty)
        }
        CommandMenu("Room") {
            ForEach(VirtualRoom.presets, id: \.name) { p in
                Button("Simulate: \(p.name)") { model.applyPreset(p) }
            }
            Button("Use Real Measurement (no simulation)") { model.applyPreset(nil) }
            Divider()
            Button("Simulator: Show Pulses") { model.exciteMode(nil) }
            ForEach([45.0, 60.0, 100.0, 128.0, 160.0], id: \.self) { f in
                Button("Simulator: Excite \(Int(f)) Hz Tone") { model.exciteMode(f) }
            }
            Divider()
            Button("Clear Treatments") { model.clearTreatments(undo: nil) }
            Button("Clear All Measurements") { model.clearMeasurements() }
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
