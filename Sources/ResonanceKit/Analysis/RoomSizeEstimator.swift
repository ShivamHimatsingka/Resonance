import Foundation

public struct RoomEstimate {
    public var dimensions: RoomDimensions
    /// 0...1: weighted share of detected peaks explained by the room's predicted modes.
    public var score: Double
    public var matchedPeaks: Int
    public var totalPeaks: Int
    public var confidence: Confidence
}

/// Estimates room length/width/height from the frequencies of the detected bass modes by finding the
/// rectangular room whose predicted modes best explain them. Needs several reliable peaks; the answer is
/// a starting point the user can correct.
public enum RoomSizeEstimator {
    public static func estimate(modes: [DetectedMode], reliableFrom: Double = 40) -> RoomEstimate? {
        let peaks = modes.filter { $0.reliable && $0.frequency <= 260 }.prefix(10)
        guard peaks.count >= 3 else { return nil }
        let freqs = peaks.map { $0.frequency }
        let weights = peaks.map { $0.prominenceDB / max(1, ($0.frequency / 60).squareRoot()) }
        let wSum = weights.reduce(0, +)
        let c = Acoustics.speedOfSound

        func score(_ L: Double, _ W: Double, _ H: Double) -> Double {
            var predicted: [(Double, Bool)] = []
            for nx in 0...8 { for ny in 0...8 { for nz in 0...6 where nx + ny + nz > 0 {
                let f = c / 2 * ((Double(nx) / L) * (Double(nx) / L) + (Double(ny) / W) * (Double(ny) / W) + (Double(nz) / H) * (Double(nz) / H)).squareRoot()
                if f <= 300 { predicted.append((f, [nx, ny, nz].filter { $0 > 0 }.count == 1)) }
            } } }
            var s = 0.0
            for (i, f) in freqs.enumerated() {
                let sigma = max(1.5, 0.02 * f)
                var best = 1e9
                for p in predicted { best = min(best, abs(p.0 - f)) }
                s += weights[i] * exp(-(best / sigma) * (best / sigma))
            }
            s /= wSum
            // Axial modes in the reliable range that the measurement does not show count against the candidate.
            var missing = 0.0
            for p in predicted where p.1 && p.0 >= max(reliableFrom, 35) && p.0 <= 200 {
                if !freqs.contains(where: { abs($0 - p.0) <= max(2.5, 0.03 * p.0) }) { missing += 1 }
            }
            return s - 0.04 * missing
        }

        var best: (Double, Double, Double, Double) = (-1, 0, 0, 0)
        var L = 2.0
        while L <= 9.0 {
            var W = 1.8
            while W <= L {
                var H = 2.2
                while H <= 3.4 {
                    let sc = score(L, W, H)
                    if sc > best.0 { best = (sc, L, W, H) }
                    H += 0.1
                }
                W += 0.1
            }
            L += 0.1
        }
        // Refine around the coarse optimum.
        var (bs, bl, bw, bh) = best
        for dl in stride(from: -0.1, through: 0.1, by: 0.02) {
            for dw in stride(from: -0.1, through: 0.1, by: 0.02) {
                for dh in stride(from: -0.1, through: 0.1, by: 0.02) {
                    let l = bl + dl, w = min(bw + dw, l), h = bh + dh
                    guard w > 1.5, h > 2.0 else { continue }
                    let sc = score(l, w, h)
                    if sc > bs { bs = sc; (bl, bw, bh) = (l, w, h) }
                }
            }
        }
        // Mode frequencies cannot tell width from height (they are interchangeable in the formula).
        // Ceilings are almost always lower than the room is wide, so take the smaller one as height.
        let lo = min(bw, bh), hi = max(bw, bh)
        if lo >= 2.2 { bh = lo; bw = hi }
        var matched = 0
        let predicted = RoomModeCalculator.predictedModes(room: RoomDimensions(length: bl, width: bw, height: bh), maxFrequency: 300)
        for f in freqs where RoomModeCalculator.match(frequency: f, in: predicted) != nil { matched += 1 }
        let confidence: Confidence = (bs > 0.8 && matched >= 4) ? .high : (bs > 0.6 && matched >= 3 ? .medium : .low)
        return RoomEstimate(dimensions: RoomDimensions(length: (bl * 20).rounded() / 20, width: (bw * 20).rounded() / 20, height: (bh * 20).rounded() / 20),
                            score: bs, matchedPeaks: matched, totalPeaks: freqs.count, confidence: confidence)
    }
}
