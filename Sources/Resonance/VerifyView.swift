import SwiftUI
import ResonanceKit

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
