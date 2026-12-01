import Foundation
import simd

/// Things the user can place in the room sandbox.
public enum SimItemKind: String, CaseIterable, Identifiable {
    case acousticPanel, bassTrap, curtain, sofa, ceilingCloud, desk, glassWindow

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .acousticPanel: return "Acoustic panel"
        case .bassTrap: return "Corner bass trap"
        case .curtain: return "Heavy curtain"
        case .sofa: return "Sofa / soft furniture"
        case .ceilingCloud: return "Ceiling cloud"
        case .desk: return "Desk / furniture"
        case .glassWindow: return "Glass window"
        }
    }

    /// Rigid obstacles reflect (a surface with a small admittance); everything else is a porous layer.
    public var isSolid: Bool { self == .desk || self == .glassWindow }

    /// Flow-resistance-like damping σ (1/s) of the porous layer (friction on air velocity).
    public var sigma: Double {
        switch self {
        case .acousticPanel: return 3500   // mineral-wool class
        case .bassTrap: return 1000        // low-density, deep
        case .curtain: return 12000
        case .sofa: return 2000
        case .ceilingCloud: return 3500
        default: return 0
        }
    }

    /// Admittance β of solid obstacles.
    public var solidBeta: Double { self == .glassWindow ? 0.06 : 0.03 }

    /// Default layer thickness in metres (for bass traps: the wedge leg).
    public var defaultThickness: Double {
        switch self {
        case .acousticPanel: return 0.10
        case .bassTrap: return 0.70
        case .curtain: return 0.04
        case .sofa: return 0.80
        case .ceilingCloud: return 0.10
        case .desk: return 0.06
        case .glassWindow: return 0.05
        }
    }

    /// Default length along the wall (x extent for free items).
    public var defaultLength: Double {
        switch self {
        case .acousticPanel: return 1.0
        case .bassTrap: return 0.6
        case .curtain: return 1.5
        case .sofa: return 1.8
        case .ceilingCloud: return 1.8
        case .desk: return 1.2
        case .glassWindow: return 1.2
        }
    }

    public var blurb: String {
        switch self {
        case .acousticPanel: return "Mineral-wool panel at ear height. Absorbs mids/highs; thin ones do almost nothing in the bass."
        case .bassTrap: return "Deep floor-to-ceiling corner absorber: the one that really tames bass modes."
        case .curtain: return "Thin and light: calms brightness and flutter echo, not bass."
        case .sofa: return "Deep soft furniture: absorbs mids/highs and some upper bass."
        case .ceilingCloud: return "Absorber over the listening position: kills ceiling reflections."
        case .desk: return "Hard desk top: reflects sound and shifts the room's modes."
        case .glassWindow: return "Reflective glass: bounces highs, absorbs a little bass."
        }
    }

    /// Effective absorber thickness seen by a wave: a corner wedge averages about half its leg.
    public func effectiveThickness(_ thickness: Double) -> Double { self == .bassTrap ? 0.6 * thickness : thickness }

    /// Normal-incidence absorption at `frequency` for a layer of the given thickness.
    public func absorption(at frequency: Double, thickness: Double) -> Double {
        switch self {
        case .desk: return 4 * solidBeta / pow(1 + solidBeta, 2)
        case .glassWindow: return frequency < 250 ? 0.10 : 0.03
        default: return PorousLayerModel.absorption(frequency: frequency, thickness: effectiveThickness(thickness), sigma: sigma)
        }
    }

    /// Mean absorption 500 Hz–2 kHz.
    public func midAlpha(thickness: Double) -> Double {
        switch self {
        case .desk, .glassWindow: return absorption(at: 1000, thickness: thickness)
        default: return PorousLayerModel.bandAlpha(thickness: effectiveThickness(thickness), sigma: sigma, from: 500, to: 2000)
        }
    }

    /// Mean absorption 63–250 Hz: porous absorbers only work here once they are thick.
    public func lowFrequencyAlpha(thickness: Double) -> Double {
        switch self {
        case .desk, .glassWindow: return absorption(at: 100, thickness: thickness)
        default: return PorousLayerModel.bandAlpha(thickness: effectiveThickness(thickness), sigma: sigma, from: 63, to: 250)
        }
    }

    /// Absorption at 1 kHz for the default thickness (headline number in the palette).
    public var nominalAlpha: Double { midAlpha(thickness: defaultThickness) }
}

public struct SimItem: Identifiable, Equatable {
    public var id = UUID()
    public var kind: SimItemKind
    /// Plan-view centre in room coordinates (metres): x along the room length, y along the width.
    public var center: SIMD2<Double>
    /// Plan-view extent in metres (for bass traps, `x` is the wedge leg length).
    public var size: SIMD2<Double>
    /// Vertical extent in metres above the floor.
    public var z0: Double
    public var z1: Double

    public init(kind: SimItemKind, center: SIMD2<Double>, size: SIMD2<Double>, z0: Double = 0, z1: Double = 2.5) {
        self.kind = kind; self.center = center; self.size = size; self.z0 = z0; self.z1 = z1
    }

    /// Layer thickness used by the absorber model.
    public var thickness: Double {
        switch kind {
        case .bassTrap: return size.x
        case .ceilingCloud: return z1 - z0
        case .sofa: return min(size.x, size.y)
        default: return min(size.x, size.y)
        }
    }
}

public struct SimScene: Equatable {
    public var length: Double
    public var width: Double
    public var height: Double
    public var speakers: [SIMD2<Double>]
    public var speakerHeight = 1.1
    public var listener: SIMD2<Double>
    public var listenerHeight = 1.2
    public var items: [SimItem] = []

    public init(room: RoomDimensions) {
        length = room.length
        width = room.width
        height = room.height
        speakers = [SIMD2(0.6, room.width * 0.3), SIMD2(0.6, room.width * 0.7)]
        listener = SIMD2(room.length * 0.62, room.width * 0.5)
    }

    public var room: RoomDimensions { RoomDimensions(length: length, width: width, height: height) }

    public mutating func resize(to room: RoomDimensions) {
        let sx = room.length / length, sy = room.width / width
        length = room.length; width = room.width
        let sz = room.height / height
        height = room.height
        func scale(_ p: SIMD2<Double>) -> SIMD2<Double> { SIMD2(p.x * sx, p.y * sy) }
        speakers = speakers.map(scale)
        listener = scale(listener)
        speakerHeight = min(speakerHeight, room.height - 0.1)
        listenerHeight = min(listenerHeight, room.height - 0.1)
        for i in items.indices {
            items[i].center = scale(items[i].center)
            items[i].z0 *= sz; items[i].z1 *= sz
        }
    }

    public func clamped(_ p: SIMD2<Double>, margin: Double = 0.15) -> SIMD2<Double> {
        SIMD2(min(max(p.x, margin), length - margin), min(max(p.y, margin), width - margin))
    }

    /// Builds an item snapped to the nearest wall (panels, curtains, windows), a corner (bass traps),
    /// the ceiling (clouds) or placed freely (furniture), at a sensible height.
    public func makeItem(_ kind: SimItemKind, near p: SIMD2<Double>, thickness: Double? = nil, centerZ: Double? = nil) -> SimItem {
        let t = thickness ?? kind.defaultThickness, l = kind.defaultLength
        let h = height
        switch kind {
        case .desk:
            return SimItem(kind: kind, center: clamped(p, margin: 0.6), size: SIMD2(l, 0.6), z0: 0.70, z1: 0.70 + t)
        case .sofa:
            return SimItem(kind: kind, center: clamped(p, margin: 0.9), size: SIMD2(l, kind.defaultThickness), z0: 0, z1: min(0.85, h))
        case .ceilingCloud:
            return SimItem(kind: kind, center: clamped(p, margin: 0.9), size: SIMD2(l, 1.2), z0: h - t, z1: h)
        case .bassTrap:
            let cx = p.x < length / 2 ? 0.0 : length
            let cy = p.y < width / 2 ? 0.0 : width
            let leg = thickness ?? kind.defaultLength
            return SimItem(kind: kind, center: SIMD2(cx, cy), size: SIMD2(leg, leg), z0: 0, z1: h)
        default:
            var (z0, z1): (Double, Double) = kind == .curtain ? (0.1, max(h - 0.2, 0.5)) : (min(0.8, h - 0.5), min(2.0, h))
            if let cz = centerZ, kind != .curtain {
                let span = min(1.2, h)
                z0 = min(max(cz - span / 2, 0), h - span); z1 = z0 + span
            }
            let dLeft = p.x, dRight = length - p.x, dBottom = p.y, dTop = width - p.y
            let m = min(dLeft, dRight, dBottom, dTop)
            if m == dLeft { return SimItem(kind: kind, center: SIMD2(t / 2, min(max(p.y, l / 2), width - l / 2)), size: SIMD2(t, l), z0: z0, z1: z1) }
            if m == dRight { return SimItem(kind: kind, center: SIMD2(length - t / 2, min(max(p.y, l / 2), width - l / 2)), size: SIMD2(t, l), z0: z0, z1: z1) }
            if m == dBottom { return SimItem(kind: kind, center: SIMD2(min(max(p.x, l / 2), length - l / 2), t / 2), size: SIMD2(l, t), z0: z0, z1: z1) }
            return SimItem(kind: kind, center: SIMD2(min(max(p.x, l / 2), length - l / 2), width - t / 2), size: SIMD2(l, t), z0: z0, z1: z1)
        }
    }

    public mutating func add(_ item: SimItem) { items.append(item) }
}

/// Converts a diagnostic hint into concrete treatments for the sandbox ("Preview Panel Placement").
public enum TreatmentPlanner {
    public static func items(for hint: PlacementHint, scene: SimScene) -> [SimItem] {
        let L = scene.length, W = scene.width
        switch hint {
        case .cornerBassTraps:
            return [SIMD2(0, 0), SIMD2(0, W), SIMD2(L, 0), SIMD2(L, W)].map { scene.makeItem(.bassTrap, near: $0 + SIMD2(L == $0.x ? -0.01 : 0.01, W == $0.y ? -0.01 : 0.01)) }
        case .sideWallFirstReflections:
            var out: [SimItem] = []
            for s in scene.speakers {
                for wallY in [0.0, W] {
                    let sy = abs(s.y - wallY), ly = abs(scene.listener.y - wallY)
                    let x = s.x + (scene.listener.x - s.x) * sy / max(sy + ly, 0.01)
                    let item = scene.makeItem(.acousticPanel, near: SIMD2(x, wallY == 0 ? 0.01 : W - 0.01))
                    if !out.contains(where: { simd_distance($0.center, item.center) < 0.5 }) { out.append(item) }
                }
            }
            return out
        case .frontWallBehindSpeakers:
            return scene.speakers.map { scene.makeItem(.acousticPanel, near: SIMD2(0.01, $0.y)) }
        case .parallelWallsBroadband:
            return [scene.makeItem(.acousticPanel, near: SIMD2(scene.listener.x, 0.01)),
                    scene.makeItem(.acousticPanel, near: SIMD2(scene.listener.x, W - 0.01)),
                    scene.makeItem(.acousticPanel, near: SIMD2(L - 0.01, W / 2))]
        }
    }
}
