import Foundation

public struct RoomDimensions: Equatable {
    public var length: Double
    public var width: Double
    public var height: Double

    public init(length: Double, width: Double, height: Double) {
        self.length = length; self.width = width; self.height = height
    }

    public var volume: Double { length * width * height }
    public var surfaceArea: Double { 2 * (length * width + length * height + width * height) }
}

public enum ModeKind: String {
    case axial = "Axial"
    case tangential = "Tangential"
    case oblique = "Oblique"
}

public struct PredictedMode: Equatable {
    public var nx: Int, ny: Int, nz: Int
    public var frequency: Double
    public var kind: ModeKind
    public var label: String { "(\(nx),\(ny),\(nz))" }
}

public enum RoomModeCalculator {
    /// Rectangular-room eigenfrequencies f = c/2 · sqrt((nx/L)² + (ny/W)² + (nz/H)²).
    public static func predictedModes(room: RoomDimensions, maxFrequency: Double = 400) -> [PredictedMode] {
        var out: [PredictedMode] = []
        for nx in 0...10 {
            for ny in 0...10 {
                for nz in 0...8 where nx + ny + nz > 0 {
                    let f = Acoustics.speedOfSound / 2 * sqrt(pow(Double(nx) / room.length, 2) + pow(Double(ny) / room.width, 2) + pow(Double(nz) / room.height, 2))
                    guard f <= maxFrequency else { continue }
                    let nonzero = [nx, ny, nz].filter { $0 > 0 }.count
                    let kind: ModeKind = nonzero == 1 ? .axial : (nonzero == 2 ? .tangential : .oblique)
                    out.append(PredictedMode(nx: nx, ny: ny, nz: nz, frequency: f, kind: kind))
                }
            }
        }
        return out.sorted { $0.frequency < $1.frequency }
    }

    /// Closest predicted mode within max(3 Hz, 4 %), preferring axial modes on near ties.
    public static func match(frequency: Double, in modes: [PredictedMode]) -> PredictedMode? {
        let tolerance = max(3.0, 0.04 * frequency)
        let candidates = modes.filter { abs($0.frequency - frequency) <= tolerance }
        return candidates.min { a, b in
            let da = abs(a.frequency - frequency) + (a.kind == .axial ? 0 : 1.5)
            let db = abs(b.frequency - frequency) + (b.kind == .axial ? 0 : 1.5)
            return da < db
        }
    }
}

public struct DetectedMode: Identifiable, Equatable {
    public var id = UUID()
    public var frequency: Double
    public var bandwidth: Double
    public var q: Double
    /// Height above the local baseline in dB (the "excess gain" the EQ should remove).
    public var prominenceDB: Double
    public var snrDB: Double?
    public var reliable: Bool
    public var matched: PredictedMode?
    /// Wavelength-derived dimension: L = c / (2 f0).
    public var halfWavelength: Double { Acoustics.speedOfSound / (2 * frequency) }

    public var dimensionHint: String {
        let hw = String(format: "%.2f m", halfWavelength)
        if let m = matched {
            return "\(m.kind.rawValue) mode \(m.label) of your room (c/2f = \(hw))"
        }
        return "No match with predicted modes: position-dependent peak or boundary interference (c/2f = \(hw))"
    }
}

public enum ModeDetector {
    public static let minimumProminence = 4.5
    public static let minimumQ = 4.0
    public static let minSNRForReliability = 20.0

    /// Finds narrowband peaks between 40 and 400 Hz as deviation above the baseline.
    public static func detect(response: FrequencyResponse, baseline: [Double], bandSNRs: [BandSNR], room: RoomDimensions?) -> [DetectedMode] {
        let smooth = response.smoothed(fraction: 24).db
        let d = zip(smooth, baseline).map { $0 - $1 }
        let freqs = response.frequencies
        let lo = max(2, FrequencyGrid.index(nearest: 40))
        let hi = min(d.count - 3, FrequencyGrid.index(nearest: 400))
        let predicted = room.map { RoomModeCalculator.predictedModes(room: $0) } ?? []
        var modes: [DetectedMode] = []
        guard hi > lo else { return [] }
        for i in lo...hi where d[i] >= minimumProminence && d[i] > d[i - 1] && d[i] >= d[i + 1] {
            let target = d[i] - 3
            let limit = FrequencyGrid.pointsPerOctave / 2
            var left = Double(i)
            var j = i
            while j > 0 && i - j < limit {
                if d[j - 1] <= target {
                    let frac = (d[j] - target) / max(d[j] - d[j - 1], 1e-9)
                    left = Double(j) - frac
                    j = -1
                    break
                }
                j -= 1
                left = Double(j)
            }
            var right = Double(i)
            var k = i
            while k < d.count - 1 && k - i < limit {
                if d[k + 1] <= target {
                    let frac = (d[k] - target) / max(d[k] - d[k + 1], 1e-9)
                    right = Double(k) + frac
                    k = d.count
                    break
                }
                k += 1
                right = Double(k)
            }
            let fLeft = 20 * pow(2, left / 48)
            let fRight = 20 * pow(2, right / 48)
            let bw = max(fRight - fLeft, 0.1)
            let f0 = freqs[i]
            let q = f0 / bw
            guard q >= minimumQ else { continue }
            let snr = BandSNRAnalyzer.snr(at: f0, in: bandSNRs)
            let reliable = (snr ?? 0) >= minSNRForReliability
            modes.append(DetectedMode(frequency: f0, bandwidth: bw, q: q, prominenceDB: d[i], snrDB: snr, reliable: reliable,
                                      matched: RoomModeCalculator.match(frequency: f0, in: predicted)))
        }
        return modes.sorted { $0.prominenceDB > $1.prominenceDB }
    }
}
