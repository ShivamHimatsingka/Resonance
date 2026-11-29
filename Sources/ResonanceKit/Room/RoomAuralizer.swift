import Foundation
import simd

/// Turns the visualizer's room + treatments into acoustic estimates and into sound you can audition.
///
/// Absorption is frequency dependent: porous materials only absorb bass once they are thick, so two
/// image-source renders (low band < 250 Hz and high band) are blended with a Linkwitz–Riley crossover.
public enum RoomAuralizer {
    public struct SurfaceAbsorption: Equatable {
        public var frontBack: Double
        public var side: Double
        public var floor: Double
        public var ceiling: Double
    }

    /// Equivalent absorption area (m² · α) of one item at mid/high frequencies (`low == false`) or in the bass,
    /// split between the surface groups of the shoebox model.
    static func absorptionArea(_ item: SimItem, room: RoomDimensions, low: Bool) -> (frontBack: Double, side: Double, floor: Double, ceiling: Double) {
        let t = item.thickness
        let alpha = low ? item.kind.lowFrequencyAlpha(thickness: t) : item.kind.midAlpha(thickness: t)
        let height = max(item.z1 - item.z0, 0.05)
        switch item.kind {
        case .sofa: return (0, 0, alpha * min(item.size.x * item.size.y, 1.8) * 1.2, 0)
        case .desk: return (0, 0, alpha * item.size.x * item.size.y * 0.5, 0)
        case .ceilingCloud: return (0, 0, 0, alpha * item.size.x * item.size.y * 1.6)   // both faces work
        case .bassTrap:
            let area = alpha * item.size.x * height
            return (area, area, 0, 0)
        default:
            let area = alpha * max(item.size.x, item.size.y) * height
            let dx = min(item.center.x, room.length - item.center.x)
            let dy = min(item.center.y, room.width - item.center.y)
            return dx <= dy ? (area, 0, 0, 0) : (0, area, 0, 0)
        }
    }

    public static func absorption(base: Double, room: RoomDimensions, items: [SimItem], low: Bool) -> SurfaceAbsorption {
        var fb = 0.0, side = 0.0, floor = 0.0, ceil = 0.0
        for item in items {
            let a = absorptionArea(item, room: room, low: low)
            fb += a.frontBack; side += a.side; floor += a.floor; ceil += a.ceiling
        }
        let fbArea = 2 * room.width * room.height, sideArea = 2 * room.length * room.height, floorArea = room.length * room.width
        return SurfaceAbsorption(frontBack: min(0.95, base + fb / fbArea), side: min(0.95, base + side / sideArea),
                                 floor: min(0.95, base + floor / floorArea), ceiling: min(0.95, base + ceil / floorArea))
    }

    /// Mean absorption coefficient implied by a measured RT60 (Sabine), clamped to a plausible range.
    public static func baseAlpha(room: RoomDimensions, measuredRT60: Double?) -> Double {
        guard let rt = measuredRT60, rt > 0.05 else { return 0.12 }
        return min(0.6, max(0.03, 0.161 * room.volume / (rt * room.surfaceArea)))
    }

    /// Estimated mid-band RT60 before and after the treatments (Sabine; a guide, not a measurement).
    public static func predictedRT60(room: RoomDimensions, measuredRT60: Double?, items: [SimItem]) -> (before: Double, after: Double) {
        let base = baseAlpha(room: room, measuredRT60: measuredRT60)
        let a0 = base * room.surfaceArea
        var delta = 0.0
        for item in items {
            let a = absorptionArea(item, room: room, low: false)
            delta += a.frontBack + a.side + a.floor + a.ceiling
        }
        return (0.161 * room.volume / a0, 0.161 * room.volume / (a0 + delta))
    }

    /// Room impulse response for the scene (speakers summed), optionally with the treatments applied.
    public static func renderRIR(room: RoomDimensions, speakers: [SIMD2<Double>], listener: SIMD2<Double>,
                                 baseAlpha: Double, items: [SimItem], sampleRate: Double, seconds: Double) -> [Double] {
        func band(low: Bool) -> [Double] {
            let a = absorption(base: baseAlpha, room: room, items: items, low: low)
            var sum = [Double](repeating: 0, count: Int(seconds * sampleRate))
            for s in speakers {
                let vr = VirtualRoom(name: "scene", dimensions: room, frontBackWallAbsorption: a.frontBack, sideWallAbsorption: a.side,
                                     floorAbsorption: a.floor, ceilingAbsorption: a.ceiling,
                                     source: SIMD3(s.x, s.y, 1.1), listener: SIMD3(listener.x, listener.y, 1.2))
                let h = vr.impulseResponse(sampleRate: sampleRate, seconds: seconds, deviceColoration: false)
                for i in 0..<min(h.count, sum.count) { sum[i] += h[i] }
            }
            return sum
        }
        let low = band(low: true), high = band(low: false)
        // Linkwitz–Riley 4th-order crossover at 250 Hz (two cascaded Butterworth sections per side).
        let lp = BiquadCascade(sections: [.lowpass(frequency: 250, sampleRate: sampleRate), .lowpass(frequency: 250, sampleRate: sampleRate)])
        let hp = BiquadCascade(sections: [.highpass(frequency: 250, sampleRate: sampleRate), .highpass(frequency: 250, sampleRate: sampleRate)])
        let l = lp.process(low), h = hp.process(high)
        return zip(l, h).map { $0 + $1 }
    }

    /// Music rendered through both rooms. Loops seamlessly (the reverb tail wraps onto the start).
    public static func auralize(room: RoomDimensions, scene: SimScene, measuredRT60: Double?, sampleRate: Double,
                                seconds: Double = 14) -> (current: [Float], treated: [Float]) {
        let base = baseAlpha(room: room, measuredRT60: measuredRT60)
        let rtBase = 0.161 * room.volume / (base * room.surfaceArea)
        let rirSeconds = min(1.4, max(0.7, rtBase * 1.5 + 0.1))
        let n = Int(seconds * sampleRate)
        var music = [Float](repeating: 0, count: n)
        let loop = MusicLoop(sampleRate: sampleRate)
        music.withUnsafeMutableBufferPointer { loop.render($0.baseAddress!, frames: n, gain: 1) }
        let dry = music.map { Double($0) }

        func render(items: [SimItem]) -> [Double] {
            let rir = renderRIR(room: room, speakers: scene.speakers, listener: scene.listener, baseAlpha: base,
                                items: items, sampleRate: sampleRate, seconds: rirSeconds)
            let wet = DSPMath.convolve(dry, rir)
            var out = [Double](repeating: 0, count: n)
            for i in 0..<wet.count { out[i % n] += wet[i] }       // wrap the tail: seamless loop
            return out
        }
        let current = render(items: []), treated = render(items: scene.items)
        var peak = 1e-9
        for v in current { peak = max(peak, abs(v)) }
        let norm = 0.8 / peak                                      // same scale for both: level differences are real
        return (current.map { Float($0 * norm) }, treated.map { Float($0 * norm) })
    }
}
