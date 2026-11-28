import SwiftUI
import ResonanceKit

extension Color {
    static let amber = Color(red: 1.0, green: 0.72, blue: 0.18)
    static let electricCyan = Color(red: 0.10, green: 0.85, blue: 1.0)
    static let emerald = Color(red: 0.20, green: 0.85, blue: 0.55)
    static let crimson = Color(red: 1.0, green: 0.28, blue: 0.32)
    static let obsidian = Color(red: 11 / 255, green: 14 / 255, blue: 20 / 255)
}

extension Confidence {
    var color: Color { self == .high ? .emerald : (self == .medium ? .amber : .secondary) }
}

struct ConfidenceChip: View {
    let confidence: Confidence
    var body: some View {
        Text(confidence.rawValue)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 7).padding(.vertical, 2)
            .background(confidence.color.opacity(0.18), in: Capsule())
            .foregroundStyle(confidence.color)
            .accessibilityLabel("Confidence \(confidence.rawValue)")
    }
}

struct HealthGauge: View {
    let health: HealthScore
    var size: CGFloat = 120

    var color: Color { health.score >= 70 ? .emerald : (health.score >= 50 ? .amber : .crimson) }

    var body: some View {
        ZStack {
            Circle().stroke(.quaternary, lineWidth: size * 0.09)
            Circle()
                .trim(from: 0, to: Double(health.score) / 100)
                .stroke(color.gradient, style: StrokeStyle(lineWidth: size * 0.09, lineCap: .round))
                .rotationEffect(.degrees(-90))
            VStack(spacing: 0) {
                Text("\(health.score)").font(.system(size: size * 0.34, weight: .semibold, design: .rounded)).monospacedDigit()
                Text(health.grade).font(.caption).foregroundStyle(.secondary)
            }
        }
        .frame(width: size, height: size)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Room health score")
        .accessibilityValue("\(health.score) out of 100, \(health.grade)")
    }
}

struct HealthBadge: View {
    @EnvironmentObject var model: AppModel
    var body: some View {
        if let h = model.analysis?.health {
            let c: Color = h.score >= 70 ? .emerald : (h.score >= 50 ? .amber : .crimson)
            HStack(spacing: 6) {
                Image(systemName: "heart.text.square.fill").foregroundStyle(c)
                Text("\(h.score)").font(.headline.monospacedDigit())
                Text("/100").font(.caption).foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10).padding(.vertical, 4)
            .background(c.opacity(0.14), in: Capsule())
            .help("Room Health Score: \(h.grade)")
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Room health score")
            .accessibilityValue("\(h.score) out of 100, \(h.grade)")
        } else {
            Text("No score yet").font(.caption).foregroundStyle(.secondary)
                .accessibilityLabel("Room health score not available yet")
        }
    }
}

struct LevelMeter: View {
    let levelDB: Double
    var body: some View {
        GeometryReader { geo in
            let fraction = min(max((levelDB + 80) / 80, 0), 1)
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                Capsule()
                    .fill(LinearGradient(colors: [.emerald, .amber, .crimson], startPoint: .leading, endPoint: .trailing))
                    .frame(width: geo.size.width * fraction)
                    .mask(alignment: .leading) { Capsule() }
            }
        }
        .frame(height: 10)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Microphone level")
        .accessibilityValue(levelDB > -119 ? String(format: "%.0f decibels full scale", levelDB) : "silent")
    }
}

struct MetricCard: View {
    let title: String
    let value: String
    var caption: String? = nil
    var tint: Color = .primary

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3.weight(.semibold).monospacedDigit()).foregroundStyle(tint).lineLimit(1).minimumScaleFactor(0.6)
            if let caption { Text(caption).font(.caption2).foregroundStyle(.secondary) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
        .accessibilityElement(children: .combine)
        .accessibilityLabel(title)
        .accessibilityValue(value + (caption.map { ". " + $0 } ?? ""))
    }
}

struct LengthField: View {
    let title: String
    @Binding var meters: Double
    let useFeet: Bool

    var body: some View {
        let factor = useFeet ? 3.28084 : 1.0
        LabeledContent(title) {
            HStack(spacing: 4) {
                TextField(title, value: Binding(get: { meters * factor }, set: { meters = min(max($0 / factor, 1.0), 30) }),
                          format: .number.precision(.fractionLength(2)))
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 80)
                    .labelsHidden()
                    .accessibilityLabel("\(title) in \(useFeet ? "feet" : "meters")")
                Text(useFeet ? "ft" : "m").foregroundStyle(.secondary)
                Stepper("", value: Binding(get: { meters }, set: { meters = min(max($0, 1.0), 30) }), in: 1...30, step: useFeet ? 0.3048 : 0.1)
                    .labelsHidden()
                    .accessibilityLabel("Adjust \(title)")
            }
        }
    }
}

struct Banner: View {
    let symbol: String
    let text: String
    var tint: Color = .amber

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: symbol).foregroundStyle(tint)
            Text(text).font(.callout).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(10)
        .background(tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
        .accessibilityElement(children: .combine)
    }
}
