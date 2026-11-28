import Foundation
import simd

/// Things the user can place in the 2D plan-view sandbox.
public enum SimItemKind: String, CaseIterable, Identifiable {
    case acousticPanel, bassTrap, curtain, sofa, desk, glassWindow

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .acousticPanel: return "Acoustic panel"
        case .bassTrap: return "Corner bass trap"
        case .curtain: return "Heavy curtain"
        case .sofa: return "Sofa / soft furniture"
        case .desk: return "Desk / furniture"
        case .glassWindow: return "Glass window"
        }
    }

    /// Nominal mid/high-frequency absorption coefficient of the material (reference values).
    public var nominalAlpha: Double {
        switch self {
        case .acousticPanel: return 0.85
        case .bassTrap: return 0.92
        case .curtain: return 0.45
        case .sofa: return 0.35
        case .desk: return 0.05
        case .glassWindow: return 0.02
        }
    }

    /// Solid, rigid obstacles reflect; the others are lossy (porous) layers made of damped air cells.
    /// Because they are real layers of finite thickness, their absorption is frequency dependent:
    /// thin panels do very little at 100 Hz while thick corner traps still work.
    public var isSolid: Bool { self == .desk || self == .glassWindow }

    /// Short description shown next to the material in the visualizer.
    public var blurb: String {
        switch self {
        case .acousticPanel: return "Absorbs mids/highs well; thin panels do little in the bass."
        case .bassTrap: return "Thick corner absorber: the only one that really tames bass modes."
        case .curtain: return "Light, thin: calms flutter echo and brightness, not bass."
        case .sofa: return "Soft furniture absorbs mids/highs and a little bass."
        case .desk: return "Hard furniture: reflects sound and changes the room's modes."
        case .glassWindow: return "Reflective at high frequencies; slightly absorbs bass."
        }
    }

    /// Absorption at low frequencies (< ~250 Hz) for a layer of the given thickness: porous absorbers only
    /// work once they are a good fraction of a quarter wavelength thick.
    public func lowFrequencyAlpha(thickness: Double) -> Double {
        switch self {
        case .acousticPanel, .curtain, .sofa: return nominalAlpha * min(1, pow(thickness / 0.25, 1.5))
        case .bassTrap: return nominalAlpha * min(1, thickness / 0.35)
        case .glassWindow: return 0.10
        case .desk: return 0.05
        }
    }

    /// Damping rate σ (1/s) of the porous layer; chosen as c / thickness so a layer is matched at its quarter-wave frequency.
    public var sigma: Double {
        switch self {
        case .acousticPanel: return 3500
        case .bassTrap: return 1200
        case .curtain: return 5200
        case .sofa: return 2500
        default: return 0
        }
    }

    public var thickness: Double {
        switch self {
        case .acousticPanel: return 0.10
        case .bassTrap: return 0.60 // leg length of the corner wedge
        case .curtain: return 0.04
        case .sofa: return 0.8
        case .desk: return 0.6
        case .glassWindow: return 0.05
        }
    }

    public var length: Double {
        switch self {
        case .acousticPanel: return 1.0
        case .bassTrap: return 0.6
        case .curtain: return 1.5
        case .sofa: return 1.8
        case .desk: return 1.2
        case .glassWindow: return 1.2
        }
    }
}

public struct SimItem: Identifiable, Equatable {
    public var id = UUID()
    public var kind: SimItemKind
    /// Center in room coordinates (metres): x along the room length, y along the width.
    public var center: SIMD2<Double>
    /// Axis-aligned extent in metres (for bass traps, `x` is the wedge leg length).
    public var size: SIMD2<Double>

    public init(kind: SimItemKind, center: SIMD2<Double>, size: SIMD2<Double>) {
        self.kind = kind; self.center = center; self.size = size
    }
}

public struct SimScene: Equatable {
    public var length: Double
    public var width: Double
    public var speakers: [SIMD2<Double>]
    public var listener: SIMD2<Double>
    public var items: [SimItem] = []

    public init(room: RoomDimensions) {
        length = room.length
        width = room.width
        speakers = [SIMD2(0.6, room.width * 0.3), SIMD2(0.6, room.width * 0.7)]
        listener = SIMD2(room.length * 0.62, room.width * 0.5)
    }

    public mutating func resize(to room: RoomDimensions) {
        let sx = room.length / length, sy = room.width / width
        length = room.length; width = room.width
        func scale(_ p: SIMD2<Double>) -> SIMD2<Double> { SIMD2(p.x * sx, p.y * sy) }
        speakers = speakers.map(scale)
        listener = scale(listener)
        for i in items.indices { items[i].center = scale(items[i].center) }
    }

    public func clamped(_ p: SIMD2<Double>, margin: Double = 0.15) -> SIMD2<Double> {
        SIMD2(min(max(p.x, margin), length - margin), min(max(p.y, margin), width - margin))
    }

    /// Builds an item snapped to the nearest wall (panels, curtains, windows), corner (bass traps) or free (desk).
    public func makeItem(_ kind: SimItemKind, near p: SIMD2<Double>, thickness: Double? = nil) -> SimItem {
        let t = thickness ?? kind.thickness, l = kind.length
        switch kind {
        case .desk, .sofa:
            return SimItem(kind: kind, center: clamped(p, margin: 0.5), size: SIMD2(l, t))
        case .bassTrap:
            let cx = p.x < length / 2 ? 0.0 : length
            let cy = p.y < width / 2 ? 0.0 : width
            let leg = thickness ?? kind.length
            return SimItem(kind: kind, center: SIMD2(cx, cy), size: SIMD2(leg, leg))
        default:
            let dLeft = p.x, dRight = length - p.x, dBottom = p.y, dTop = width - p.y
            let m = min(dLeft, dRight, dBottom, dTop)
            if m == dLeft { return SimItem(kind: kind, center: SIMD2(t / 2, min(max(p.y, l / 2), width - l / 2)), size: SIMD2(t, l)) }
            if m == dRight { return SimItem(kind: kind, center: SIMD2(length - t / 2, min(max(p.y, l / 2), width - l / 2)), size: SIMD2(t, l)) }
            if m == dBottom { return SimItem(kind: kind, center: SIMD2(min(max(p.x, l / 2), length - l / 2), t / 2), size: SIMD2(l, t)) }
            return SimItem(kind: kind, center: SIMD2(min(max(p.x, l / 2), length - l / 2), width - t / 2), size: SIMD2(l, t))
        }
    }

    public mutating func add(_ item: SimItem) { items.append(item) }
}

/// Rasterised scene: per-cell solid flag and porous damping rate σ.
public struct SimGrid {
    public static let wallCells = 3
    public let n: Int
    public let dx: Double
    public let originX: Int
    public let originY: Int
    public let cellsX: Int
    public let cellsY: Int
    public var solid: [Float]
    public var sigma: [Float]

    /// Boundary absorption of the room walls (drywall α ≈ 0.04) expressed as a thin damped layer.
    static let wallSigma: Float = 2000 * 0.04

    public init(scene: SimScene, size n: Int) {
        self.n = n
        let usable = n - 2 * (SimGrid.wallCells + 2)
        dx = max(scene.length, scene.width) / Double(usable)
        cellsX = Int((scene.length / dx).rounded())
        cellsY = Int((scene.width / dx).rounded())
        originX = (n - cellsX) / 2
        originY = (n - cellsY) / 2
        solid = [Float](repeating: 1, count: n * n)
        sigma = [Float](repeating: 0, count: n * n)
        for y in originY..<(originY + cellsY) {
            for x in originX..<(originX + cellsX) { solid[y * n + x] = 0 }
        }
        // Wall-adjacent air cells carry the drywall absorption.
        for y in originY..<(originY + cellsY) {
            for x in originX..<(originX + cellsX) where x == originX || y == originY || x == originX + cellsX - 1 || y == originY + cellsY - 1 {
                sigma[y * n + x] = SimGrid.wallSigma
            }
        }
        for item in scene.items { rasterize(item) }
    }

    public func cell(for p: SIMD2<Double>) -> SIMD2<Int> {
        SIMD2(originX + Int((p.x / dx).rounded()), originY + Int((p.y / dx).rounded()))
    }

    private mutating func rasterize(_ item: SimItem) {
        func fill(_ x: Int, _ y: Int) {
            guard x >= originX, x < originX + cellsX, y >= originY, y < originY + cellsY else { return }
            if item.kind.isSolid {
                solid[y * n + x] = 1
                sigma[y * n + x] = 0
            } else if solid[y * n + x] == 0 {
                sigma[y * n + x] = max(sigma[y * n + x], Float(item.kind.sigma))
            }
        }
        if item.kind == .bassTrap {
            let cx = item.center.x < Double(cellsX) * dx / 2 ? 0.0 : Double(cellsX) * dx
            let cy = item.center.y < Double(cellsY) * dx / 2 ? 0.0 : Double(cellsY) * dx
            let leg = item.size.x
            for y in originY..<(originY + cellsY) {
                for x in originX..<(originX + cellsX) {
                    let px = Double(x - originX) * dx, py = Double(y - originY) * dx
                    if abs(px - cx) + abs(py - cy) <= leg { fill(x, y) }
                }
            }
            return
        }
        let x0 = originX + Int(((item.center.x - item.size.x / 2) / dx).rounded())
        let x1 = originX + Int(((item.center.x + item.size.x / 2) / dx).rounded())
        let y0 = originY + Int(((item.center.y - item.size.y / 2) / dx).rounded())
        let y1 = originY + Int(((item.center.y + item.size.y / 2) / dx).rounded())
        for y in y0..<max(y1, y0 + 1) {
            for x in x0..<max(x1, x0 + 1) { fill(x, y) }
        }
    }
}

/// CPU reference implementation of the same FDTD update the Metal kernel performs. It is used by the
/// tests to validate stability, boundary behaviour and mode frequencies against theory.
public final class FDTDReference {
    public let grid: SimGrid
    public let lambda2: Float = 0.45
    public let dt: Double
    private var prev: [Float]
    private var cur: [Float]
    private var next: [Float]

    public init(grid: SimGrid) {
        self.grid = grid
        self.dt = (0.45).squareRoot() * grid.dx / Acoustics.speedOfSound
        let count = grid.n * grid.n
        prev = [Float](repeating: 0, count: count)
        cur = prev
        next = prev
    }

    public func pressure(at cell: SIMD2<Int>) -> Float { cur[cell.y * grid.n + cell.x] }

    public var totalEnergy: Double {
        var s = 0.0
        for v in cur { s += Double(v) * Double(v) }
        return s
    }

    public func step(source: Float = 0, at src: SIMD2<Int>? = nil) {
        let n = grid.n
        for y in 1..<(n - 1) {
            for x in 1..<(n - 1) {
                let i = y * n + x
                if grid.solid[i] > 0.5 { next[i] = 0; continue }
                let c = cur[i]
                @inline(__always) func nb(_ j: Int) -> Float { grid.solid[j] > 0.5 ? c : cur[j] }
                let lap = nb(i + 1) + nb(i - 1) + nb(i + n) + nb(i - n) - 4 * c
                let sd = 0.5 * grid.sigma[i] * Float(dt)
                next[i] = (2 * c - prev[i] * (1 - sd) + lambda2 * lap) / (1 + sd)
            }
        }
        if let s = src { next[s.y * n + s.x] += source }
        (prev, cur, next) = (cur, next, prev)
    }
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
