import SwiftUI
import Charts
import ResonanceKit

private struct CurvePoint: Identifiable {
    let id: Int
    let f: Double
    let v: Double
}

private func points(_ f: [Double], _ v: [Double], lo: Double, hi: Double) -> [CurvePoint] {
    zip(f, v).enumerated().compactMap { i, p in p.0 >= lo && p.0 <= hi ? CurvePoint(id: i, f: p.0, v: p.1) : nil }
}

struct FrequencyChartView: View {
    let analysis: AnalysisResult
    var solution: PEQSolution?
    var predicted: FrequencyResponse?
    var bassOnly = false
    var showModes = true
    @State private var selection: Double?

    private var range: ClosedRange<Double> { bassOnly ? 30...500 : 20...20000 }

    var body: some View {
        let raw = analysis.response.smoothed(fraction: 12)
        let lo = range.lowerBound, hi = range.upperBound
        Chart {
            ForEach(points(raw.frequencies, raw.db, lo: lo, hi: hi)) { p in
                LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("Series", "Raw room"))
                    .foregroundStyle(by: .value("Series", "Raw room"))
                    .lineStyle(StrokeStyle(lineWidth: 2))
            }
            ForEach(points(raw.frequencies, analysis.baseline, lo: lo, hi: hi)) { p in
                LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("Series", "Baseline (mic & speaker)"))
                    .foregroundStyle(by: .value("Series", "Baseline (mic & speaker)"))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            }
            if let s = solution {
                ForEach(points(raw.frequencies, s.correctionCurve, lo: lo, hi: hi)) { p in
                    LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("Series", "Auto-PEQ filter"))
                        .foregroundStyle(by: .value("Series", "Auto-PEQ filter"))
                }
            }
            if let pr = predicted?.smoothed(fraction: 12) {
                ForEach(points(pr.frequencies, pr.db, lo: lo, hi: hi)) { p in
                    LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("Series", "Predicted corrected"))
                        .foregroundStyle(by: .value("Series", "Predicted corrected"))
                        .lineStyle(StrokeStyle(lineWidth: 2))
                }
            }
            if showModes {
                ForEach(analysis.modes.prefix(6)) { m in
                    PointMark(x: .value("Frequency (Hz)", m.frequency), y: .value("Level (dB)", raw.value(at: m.frequency)))
                        .symbol(.diamond).symbolSize(70)
                        .foregroundStyle(m.reliable ? Color.crimson : Color.secondary)
                        .annotation(position: .top, spacing: 2) {
                            Text(String(format: "%.0f Hz\n+%.1f", m.frequency, m.prominenceDB))
                                .font(.system(size: 9, weight: .medium).monospacedDigit())
                                .multilineTextAlignment(.center)
                                .foregroundStyle(m.reliable ? Color.crimson : Color.secondary)
                        }
                }
            }
            if analysis.reliableFromHz > 40 && lo < analysis.reliableFromHz {
                RectangleMark(xStart: .value("f", lo), xEnd: .value("f", min(analysis.reliableFromHz, hi)), yStart: .value("a", -30), yEnd: .value("b", 24))
                    .foregroundStyle(Color.secondary.opacity(0.10))
            }
            if let sel = selection {
                RuleMark(x: .value("Frequency (Hz)", sel)).foregroundStyle(.secondary.opacity(0.6))
                    .annotation(position: .top, overflowResolution: .init(x: .fit(to: .chart), y: .disabled)) {
                        VStack(alignment: .leading, spacing: 1) {
                            Text(String(format: "%.0f Hz", sel)).font(.caption.weight(.semibold))
                            Text(String(format: "Raw %+.1f dB", raw.value(at: sel))).foregroundStyle(Color.amber)
                            if let pr = predicted { Text(String(format: "Corrected %+.1f dB", pr.value(at: sel))).foregroundStyle(Color.emerald) }
                        }
                        .font(.caption2.monospacedDigit())
                        .padding(5).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 6))
                    }
            }
        }
        .chartForegroundStyleScale([
            "Raw room": Color.amber,
            "Baseline (mic & speaker)": Color.gray,
            "Auto-PEQ filter": Color.electricCyan,
            "Predicted corrected": Color.emerald
        ])
        .chartXScale(domain: lo...hi, type: .log)
        .chartYScale(domain: -30...24)
        .chartXSelection(value: $selection)
        .chartXAxis {
            AxisMarks(values: bassOnly ? [30, 50, 80, 120, 200, 300, 500] : [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]) { v in
                AxisGridLine(); AxisTick()
                AxisValueLabel { if let d = v.as(Double.self) { Text(d >= 1000 ? "\(Int(d / 1000))k" : "\(Int(d))") } }
            }
        }
        .chartYAxisLabel("dB (relative, uncalibrated mic)")
        .chartLegend(position: .bottom, alignment: .leading)
        .accessibilityLabel("Frequency response chart")
        .accessibilityValue(summary)
    }

    private var summary: String {
        let m = analysis.modes.prefix(3).map { String(format: "%.0f hertz, plus %.1f decibels", $0.frequency, $0.prominenceDB) }.joined(separator: "; ")
        return "Raw room response with \(analysis.modes.count) detected modes. Strongest: \(m.isEmpty ? "none" : m)."
    }
}

struct ImpulseChartView: View {
    let analysis: AnalysisResult
    let record: MeasurementRecord

    private struct Bin: Identifiable { let id: Int; let t: Double; let lo: Double; let hi: Double }

    private var bins: [Bin] {
        let ir = record.ir
        let fs = ir.sampleRate
        let start = max(0, ir.directIndex - Int(0.005 * fs))
        let end = min(ir.samples.count, ir.directIndex + Int(0.4 * fs))
        guard end > start else { return [] }
        let count = 700
        let per = max(1, (end - start) / count)
        let norm = max(abs(ir.samples[ir.directIndex]), 1e-12)
        return (0..<count).compactMap { b in
            let a = start + b * per
            guard a + per <= end else { return nil }
            var lo = 0.0, hi = 0.0
            for i in a..<(a + per) { lo = min(lo, ir.samples[i]); hi = max(hi, ir.samples[i]) }
            return Bin(id: b, t: Double(a - ir.directIndex) / fs * 1000, lo: lo / norm, hi: hi / norm)
        }
    }

    var body: some View {
        Chart {
            ForEach(bins) { b in
                RectangleMark(x: .value("Time (ms)", b.t), yStart: .value("min", b.lo), yEnd: .value("max", b.hi), width: 1.5)
                    .foregroundStyle(Color.electricCyan)
            }
            ForEach(analysis.reflections.reflections.prefix(6)) { r in
                RuleMark(x: .value("Time (ms)", r.delayMS))
                    .foregroundStyle(Color.amber.opacity(0.8)).lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    .annotation(position: .top, alignment: .leading, spacing: 0, overflowResolution: .init(x: .fit(to: .chart), y: .disabled)) {
                        Text(String(format: "%.1f ms\n%.1f m", r.delayMS, r.pathDifference))
                            .font(.system(size: 9).monospacedDigit()).foregroundStyle(Color.amber)
                    }
            }
        }
        .chartXScale(domain: -5...400)
        .chartYScale(domain: -1.2...1.4)
        .chartXAxisLabel("Time after direct sound (ms)")
        .chartYAxis(.hidden)
        .accessibilityLabel("Impulse response waveform with \(analysis.reflections.reflections.count) early reflection markers")
    }
}

struct DecayChartView: View {
    let metrics: DecayMetrics

    var body: some View {
        let pts = metrics.edcDB.enumerated().map { CurvePoint(id: $0.offset, f: Double($0.offset) * metrics.edcStep, v: $0.element) }
        Chart {
            ForEach(pts) { p in
                LineMark(x: .value("Time (s)", p.f), y: .value("Energy (dB)", p.v))
                    .foregroundStyle(Color.emerald)
            }
            RuleMark(y: .value("−5 dB", -5)).foregroundStyle(.secondary.opacity(0.4)).lineStyle(StrokeStyle(dash: [2, 3]))
            RuleMark(y: .value("−25 dB", -25)).foregroundStyle(.secondary.opacity(0.4)).lineStyle(StrokeStyle(dash: [2, 3]))
        }
        .chartYScale(domain: -70...3)
        .chartXAxisLabel("Time (s)")
        .chartYAxisLabel("Schroeder decay (dB)")
        .accessibilityLabel("Energy decay curve")
        .accessibilityValue(metrics.rt60.map { String(format: "Reverberation time %.2f seconds", $0) } ?? "Reverberation time not available")
    }
}

struct VerificationChartView: View {
    let v: VerificationResult
    @State private var selection: Double?

    var body: some View {
        let lo = 30.0, hi = 500.0
        let before = v.before.smoothed(fraction: 12), after = v.after.smoothed(fraction: 12)
        Chart {
            ForEach(points(before.frequencies, before.db, lo: lo, hi: hi)) { p in
                LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("S", "Before"))
                    .foregroundStyle(by: .value("Series", "Before (raw room)"))
            }
            ForEach(points(after.frequencies, after.db, lo: lo, hi: hi)) { p in
                LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("S", "After"))
                    .foregroundStyle(by: .value("Series", "After (measured with EQ)"))
                    .lineStyle(StrokeStyle(lineWidth: 2))
            }
            ForEach(points(v.before.frequencies, v.predictedDelta, lo: lo, hi: hi)) { p in
                LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("S", "Predicted"))
                    .foregroundStyle(by: .value("Series", "Predicted change"))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
            }
            ForEach(points(v.before.frequencies, v.measuredDelta, lo: lo, hi: hi)) { p in
                LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("S", "Measured"))
                    .foregroundStyle(by: .value("Series", "Measured change"))
            }
        }
        .chartForegroundStyleScale([
            "Before (raw room)": Color.amber, "After (measured with EQ)": Color.emerald,
            "Predicted change": Color.gray, "Measured change": Color.electricCyan
        ])
        .chartXScale(domain: lo...hi, type: .log)
        .chartYScale(domain: -24...20)
        .chartXAxis {
            AxisMarks(values: [30, 50, 80, 120, 200, 300, 500]) { v in
                AxisGridLine(); AxisTick()
                AxisValueLabel { if let d = v.as(Double.self) { Text("\(Int(d))") } }
            }
        }
        .chartLegend(position: .bottom, alignment: .leading)
        .accessibilityLabel("Before and after verification chart")
        .accessibilityValue(String(format: "Narrowband deviation improved by %.0f percent", v.improvementPercent))
    }
}


/// Bass response at the listener: simulated bare room vs simulated room with materials, plus the measurement.
struct SimResponseChartView: View {
    let current: FrequencyResponse?
    let treated: FrequencyResponse?
    let measured: FrequencyResponse?
    let computing: Bool
    var hasMaterials: Bool

    private func rel(_ r: FrequencyResponse) -> [Double] {
        let lo = FrequencyGrid.index(nearest: 60), hi = FrequencyGrid.index(nearest: 300)
        let mean = r.db[lo...hi].reduce(0, +) / Double(hi - lo + 1)
        return r.db.map { $0 - mean }
    }

    var body: some View {
        let lo = 30.0, hi = 300.0
        Chart {
            if let m = measured {
                let sm = m.smoothed(fraction: 12)
                ForEach(points(sm.frequencies, rel(sm), lo: lo, hi: hi)) { p in
                    LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("S", "Measured"))
                        .foregroundStyle(by: .value("Series", "Your measurement"))
                        .lineStyle(StrokeStyle(lineWidth: 1.2, dash: [4, 3]))
                }
            }
            if let c = current {
                let sm = c.smoothed(fraction: 12)
                ForEach(points(sm.frequencies, rel(sm), lo: lo, hi: hi)) { p in
                    LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("S", "Sim"))
                        .foregroundStyle(by: .value("Series", "Simulated: current room"))
                        .lineStyle(StrokeStyle(lineWidth: 2))
                }
            }
            if hasMaterials, let t = treated {
                let sm = t.smoothed(fraction: 12)
                ForEach(points(sm.frequencies, rel(sm), lo: lo, hi: hi)) { p in
                    LineMark(x: .value("Frequency (Hz)", p.f), y: .value("Level (dB)", p.v), series: .value("S", "Treated"))
                        .foregroundStyle(by: .value("Series", "Simulated: with materials"))
                        .lineStyle(StrokeStyle(lineWidth: 2))
                }
            }
        }
        .chartForegroundStyleScale([
            "Your measurement": Color.gray,
            "Simulated: current room": Color.amber,
            "Simulated: with materials": Color.emerald
        ])
        .chartXScale(domain: lo...hi, type: .log)
        .chartYScale(domain: -24...18)
        .chartXAxis {
            AxisMarks(values: [30, 50, 80, 120, 200, 300]) { v in
                AxisGridLine(); AxisTick()
                AxisValueLabel { if let d = v.as(Double.self) { Text("\(Int(d))") } }
            }
        }
        .chartYAxisLabel("dB at listener (relative)")
        .chartLegend(position: .bottom, alignment: .leading)
        .overlay(alignment: .topTrailing) { if computing { ProgressView().controlSize(.small).padding(6) } }
        .accessibilityLabel("Simulated bass response at the listener")
        .accessibilityValue(hasMaterials ? "Showing the current room and the room with your materials" : "Showing the current room")
    }
}
