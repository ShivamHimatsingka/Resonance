import SwiftUI
import ResonanceKit

struct ResultsView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        if let a = model.analysis {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    HStack(alignment: .center, spacing: 24) {
                        HealthGauge(health: a.health, size: 130)
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Room Health").font(.title2.weight(.semibold))
                            ForEach(a.health.components) { c in
                                HStack {
                                    Text(c.name).frame(width: 130, alignment: .leading)
                                    ProgressView(value: c.maxPenalty - c.penalty, total: c.maxPenalty)
                                        .tint(c.penalty < c.maxPenalty * 0.3 ? Color.emerald : (c.penalty < c.maxPenalty * 0.7 ? Color.amber : Color.crimson))
                                        .frame(width: 110)
                                        .accessibilityLabel(c.name)
                                        .accessibilityValue(c.explanation)
                                    Text(c.explanation).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                                }
                            }
                        }
                    }
                    Banner(symbol: "mic.badge.xmark",
                           text: "Uncalibrated built-in mic: narrow peaks, reverberation and reflections are reliable. Overall tonal balance and absolute levels are not shown as fact. Data averaged from \(a.positionsUsed) position\(a.positionsUsed == 1 ? "" : "s").",
                           tint: .electricCyan)
                    if a.linearityFlagged {
                        Banner(symbol: "exclamationmark.triangle.fill", text: "The linearity check suggests the microphone or system applied AGC or compression. Turn down the sweep level and make sure nothing else is playing; bass values are less trustworthy.")
                    }
                    metricGrid(a)
                    HStack {
                        Button("Open Visualizer & Hear It", systemImage: "cube.transparent") { model.step = .fix }.buttonStyle(.borderedProminent)
                        Button("Estimate Room Size", systemImage: "ruler") { model.estimateRoomSize(); model.step = .setup }
                    }
                    GroupBox("How accurate is this? (checks on your measurement)") { trustList(a) }
                    GroupBox("Prove the app itself is accurate") { selfTestBox }
                    GroupBox("Room modes (40–400 Hz)") { modesTable(a) }
                    GroupBox("Early reflections & flutter echo") { reflections(a) }
                }
                .padding(20)
            }
        } else {
            ContentUnavailableView("No results yet", systemImage: "chart.xyaxis.line",
                                   description: Text("Measure the room (or pick a virtual room) to see its acoustic diagnostics."))
        }
    }

    private func trustList(_ a: AnalysisResult) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(a.trust) { c in
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: c.status == .good ? "checkmark.circle.fill" : (c.status == .caution ? "exclamationmark.triangle.fill" : "xmark.octagon.fill"))
                        .foregroundStyle(c.status == .good ? Color.emerald : (c.status == .caution ? Color.amber : Color.crimson))
                    VStack(alignment: .leading, spacing: 1) {
                        Text(c.title).font(.callout.weight(.medium))
                        Text(c.detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityLabel("\(c.title): \(c.status == .good ? "good" : (c.status == .caution ? "caution" : "poor")). \(c.detail)")
            }
            Text("The final proof is the Verify step: re-measure with the EQ applied and compare the real change with the predicted one.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var selfTestBox: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Runs the full pipeline (sweep → deconvolution → modes → RT60 → Auto-PEQ → verify) on a virtual room whose true modes and reverb time are known exactly, then shows the error.")
                .font(.caption).foregroundStyle(.secondary)
            Button(model.selfTestRunning ? "Running…" : "Run Accuracy Self-Test", systemImage: "checkmark.shield") { model.runSelfTest() }
                .disabled(model.selfTestRunning)
            if let r = model.selfTest {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 4) {
                    GridRow { Text("Room"); Text(r.roomName) }
                    GridRow { Text("Modes matched to theory"); Text("\(r.modesMatched) of \(r.modesFound), mean error \(String(format: "%.1f", r.meanFrequencyErrorHz)) Hz") }
                    GridRow { Text("RT60"); Text(String(format: "measured %.2f s vs true %.2f s (%.1f %% error)", r.rt60Measured, r.rt60Truth, r.rt60ErrorPercent)) }
                    GridRow { Text("Auto-PEQ"); Text(String(format: "%.0f %% less narrowband error, prediction off by %.1f dB", r.eqImprovementPercent, r.eqPredictionErrorDB)) }
                    GridRow { Text("Verdict"); Text(r.passed ? "PASS: the analysis chain recovers known values" : "FAIL").foregroundStyle(r.passed ? Color.emerald : Color.crimson) }
                }
                .font(.callout.monospacedDigit())
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func metricGrid(_ a: AnalysisResult) -> some View {
        let mid = a.reverb.midBandRT60
        let b = a.reverb.bands.first { $0.center == 1000 }?.metrics ?? a.reverb.broadband
        return LazyVGrid(columns: [GridItem(.adaptive(minimum: 130), spacing: 10)], spacing: 10) {
            MetricCard(title: "RT60 (mid band)", value: mid.map { String(format: "%.2f s", $0) } ?? "n/a",
                       caption: "Target 0.25–0.5 s", tint: (mid ?? 0.4) > 0.55 ? .amber : .primary)
            MetricCard(title: "EDT (1 kHz)", value: b.edt.map { String(format: "%.2f s", $0) } ?? "n/a", caption: "Early decay time")
            MetricCard(title: "C50 (1 kHz)", value: b.c50.map { String(format: "%.1f dB", $0) } ?? "n/a", caption: "Speech clarity")
            MetricCard(title: "C80 (1 kHz)", value: b.c80.map { String(format: "%.1f dB", $0) } ?? "n/a", caption: "Music clarity")
            MetricCard(title: "Bass data valid from", value: String(format: "%.0f Hz", a.reliableFromHz), caption: "SNR ≥ 20 dB above this")
        }
    }

    private func modesTable(_ a: AnalysisResult) -> some View {
        Group {
            if a.modes.isEmpty {
                Text("No narrowband resonances above +4.5 dB were found in the reliable range.")
                    .foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
            } else {
                Table(a.modes) {
                    TableColumn("Frequency") { m in Text(String(format: "%.1f Hz", m.frequency)).monospacedDigit() }.width(80)
                    TableColumn("Excess") { m in Text(String(format: "+%.1f dB", m.prominenceDB)).monospacedDigit().foregroundStyle(Color.crimson) }.width(70)
                    TableColumn("Q") { m in Text(String(format: "%.1f", m.q)).monospacedDigit() }.width(45)
                    TableColumn("Bandwidth") { m in Text(String(format: "%.1f Hz", m.bandwidth)).monospacedDigit() }.width(80)
                    TableColumn("Likely cause") { m in
                        Text(m.dimensionHint).font(.caption).lineLimit(2)
                            .accessibilityLabel("\(Int(m.frequency)) hertz mode. \(m.dimensionHint)")
                    }
                    TableColumn("Confidence") { m in
                        ConfidenceChip(confidence: !m.reliable ? .low : (m.matched != nil ? .high : .medium))
                    }.width(80)
                }
                .frame(height: min(CGFloat(a.modes.count) * 28 + 40, 280))
            }
        }
    }

    private func reflections(_ a: AnalysisResult) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            if let f = a.reflections.flutter {
                Label(String(format: "Flutter echo: repeats every %.1f ms, parallel surfaces about %@ apart", f.periodMS, model.formatLength(f.separation)),
                      systemImage: "arrow.left.and.right.righttriangle.left.righttriangle.right.fill")
                    .foregroundStyle(Color.crimson)
            }
            if a.reflections.reflections.isEmpty {
                Text("No distinct early reflections were found.").foregroundStyle(.secondary)
            }
            ForEach(a.reflections.reflections) { r in
                HStack {
                    Text(String(format: "%.1f ms", r.delayMS)).monospacedDigit().frame(width: 70, alignment: .leading)
                    Text(String(format: "%.1f dB", r.levelDB)).monospacedDigit().frame(width: 70, alignment: .leading)
                    Text("+\(model.formatLength(r.pathDifference)) path · surface ≈ \(model.formatLength(r.colocatedSurfaceDistance)) if speaker and mic are close")
                        .font(.caption).foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct InspectorView: View {
    @EnvironmentObject var model: AppModel
    @State private var tab = 0

    var body: some View {
        VStack(spacing: 0) {
            Picker("Diagnostics", selection: $tab) {
                Text("Frequency & PEQ").tag(0)
                Text("Impulse & RT60").tag(1)
                Text("Fix Checklist").tag(2)
            }
            .pickerStyle(.segmented).labelsHidden().padding(10)
            .accessibilityLabel("Diagnostics tabs")
            Divider()
            if let a = model.analysis {
                switch tab {
                case 0: FrequencyTab(analysis: a)
                case 1: ImpulseTab(analysis: a)
                default: FixesTab(analysis: a)
                }
            } else {
                ContentUnavailableView("Nothing measured", systemImage: "waveform.slash", description: Text("Diagnostics appear after your first measurement."))
            }
        }
    }
}

struct FrequencyTab: View {
    @EnvironmentObject var model: AppModel
    let analysis: AnalysisResult
    @State private var bassOnly = true

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Picker("Range", selection: $bassOnly) {
                    Text("Bass 30–500 Hz").tag(true)
                    Text("Full 20 Hz–20 kHz").tag(false)
                }.pickerStyle(.segmented).labelsHidden()
                FrequencyChartView(analysis: analysis, solution: model.solution, predicted: model.predictedResponse, bassOnly: bassOnly)
                    .frame(height: 300)
                if let s = model.solution {
                    GroupBox("Auto-PEQ (cuts only)") {
                        VStack(alignment: .leading, spacing: 6) {
                            if s.filters.isEmpty {
                                Text("No cuts needed: no reliable narrow peak exceeds the threshold.").foregroundStyle(.secondary)
                            }
                            ForEach($model.filters) { $f in
                                HStack {
                                    Toggle("Filter \(f.id.uuidString.prefix(4))", isOn: $f.enabled).labelsHidden()
                                        .onChange(of: f.enabled) { _, _ in model.updateFilterToggle() }
                                    Text(String(format: "%.1f Hz", f.frequency)).monospacedDigit().frame(width: 76, alignment: .leading)
                                    Text(String(format: "Q %.1f", f.q)).monospacedDigit().frame(width: 52, alignment: .leading)
                                    Text(String(format: "%.1f dB", f.gainDB)).monospacedDigit().foregroundStyle(Color.electricCyan)
                                }
                                .accessibilityElement(children: .combine)
                                .accessibilityLabel("Filter at \(Int(f.frequency)) hertz, Q \(String(format: "%.1f", f.q)), gain \(String(format: "%.1f", f.gainDB)) decibels")
                            }
                            Text(String(format: "Narrowband deviation: %.1f dB RMS → %.1f dB predicted", s.rmsBefore, s.rmsAfter))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    AuditionPanel()
                    Menu("Export PEQ Filters (.txt)") {
                        ForEach(ExportFormat.allCases) { f in Button(f.rawValue) { model.exportEQ(f) } }
                    }
                    .disabled(model.filters.filter { $0.enabled }.isEmpty)
                }
            }
            .padding(14)
        }
    }
}

struct ImpulseTab: View {
    @EnvironmentObject var model: AppModel
    let analysis: AnalysisResult

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let r = model.records.first {
                    Text("Room impulse response").font(.headline)
                    ImpulseChartView(analysis: analysis, record: r).frame(height: 200)
                }
                Text("Energy decay").font(.headline)
                DecayChartView(metrics: analysis.reverb.broadband).frame(height: 170)
                Grid(horizontalSpacing: 8, verticalSpacing: 8) {
                    GridRow {
                        MetricCard(title: "RT60 (T20)", value: analysis.reverb.broadband.t20.map { String(format: "%.2f s", $0) } ?? "n/a",
                                   caption: String(format: "%.0f dB dynamic range", analysis.reverb.broadband.dynamicRangeDB))
                        MetricCard(title: "C50 / C80", value: String(format: "%@ / %@",
                                   analysis.reverb.broadband.c50.map { String(format: "%.1f", $0) } ?? "–",
                                   analysis.reverb.broadband.c80.map { String(format: "%.1f", $0) } ?? "–"), caption: "dB")
                    }
                }
                GroupBox("RT60 by octave band") {
                    ForEach(analysis.reverb.bands) { b in
                        HStack {
                            Text(b.center >= 1000 ? "\(Int(b.center / 1000)) kHz" : "\(Int(b.center)) Hz").frame(width: 60, alignment: .leading)
                            Text(b.metrics.rt60.map { String(format: "%.2f s", $0) } ?? "n/a").monospacedDigit().frame(width: 70, alignment: .leading)
                            if !b.metrics.reliable { Text("low confidence").font(.caption).foregroundStyle(Color.amber) }
                            Spacer()
                        }
                        .accessibilityElement(children: .combine)
                    }
                }
            }
            .padding(14)
        }
    }
}

struct FixesTab: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.undoManager) private var undo
    let analysis: AnalysisResult

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                if analysis.recommendations.isEmpty {
                    ContentUnavailableView("Nothing to fix", systemImage: "checkmark.circle", description: Text("No significant problems were found."))
                }
                ForEach(Array(analysis.recommendations.enumerated()), id: \.element.id) { i, r in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("\(i + 1)").font(.caption.weight(.bold)).frame(width: 22, height: 22)
                                .background(Color.electricCyan.opacity(0.2), in: Circle())
                            Text(r.title).font(.headline)
                            Spacer()
                            ConfidenceChip(confidence: r.confidence)
                        }
                        Text(r.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        if let hint = r.placement {
                            Button("Preview Panel Placement", systemImage: "square.dashed.inset.filled") {
                                model.preview(hint, undo: undo)
                            }
                            .controlSize(.small)
                            .help("Place suggested treatment on the room map to see the wave impact")
                        }
                    }
                    .padding(12)
                    .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 10))
                    .accessibilityElement(children: .contain)
                    .accessibilityLabel("Recommendation \(i + 1): \(r.title). Confidence \(r.confidence.rawValue)")
                }
            }
            .padding(14)
        }
    }
}

struct AuditionPanel: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        GroupBox("Live A/B audition") {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Signal", selection: Binding(get: { sourceTag }, set: { setSource($0) })) {
                    Text("Strings, bass & drums").tag(0)
                    Text("Pink noise").tag(1)
                }
                .pickerStyle(.segmented)
                Picker("Mode", selection: Binding(get: { model.auditionCorrected }, set: { model.setAuditionCorrected($0) })) {
                    Text("Bypass (Raw Room)").tag(false)
                    Text("Corrected (Auto-PEQ)").tag(true)
                }
                .pickerStyle(.segmented)
                .accessibilityLabel("Audition mode")
                HStack {
                    Button(model.auditionRunning ? "Stop" : "Play", systemImage: model.auditionRunning ? "stop.fill" : "play.fill") { model.toggleAudition() }
                        .buttonStyle(.borderedProminent)
                    Slider(value: Binding(get: { model.auditionLevelDB }, set: { model.setAuditionLevel($0) }), in: -50...(-8))
                        .accessibilityLabel("Audition volume")
                        .accessibilityValue(String(format: "%.0f decibels", model.auditionLevelDB))
                    Image(systemName: "speaker.wave.2")
                }
                LevelMeter(levelDB: model.auditionPeak > 0 ? Double(20 * log10(model.auditionPeak)) : -120)
                Text("Plays through \(model.selectedOutput?.name ?? "the default output"). Toggle during playback: the boomy resonances should drop immediately.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var sourceTag: Int { model.auditionSource == .pinkNoise ? 1 : 0 }
    private func setSource(_ t: Int) { model.changeAuditionSource(t == 1 ? .pinkNoise : .musicLoop) }
}
