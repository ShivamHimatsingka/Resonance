import Foundation
import simd

public enum RoomFace: Equatable { case xMin, xMax, yMin, yMax, floor, ceiling }

public enum PickResult: Equatable {
    case speaker(Int)
    case listener
    case surface(point: SIMD3<Double>, face: RoomFace)
    case none
}

/// Perspective orbit camera around the room, z up. Shared by the renderer, the SwiftUI overlay and mouse picking.
public struct OrbitCamera: Equatable {
    public var target: SIMD3<Double>
    public var yaw: Double
    public var pitch: Double
    public var distance: Double
    public var fovY: Double = 38 * Double.pi / 180

    public init(target: SIMD3<Double>, yaw: Double, pitch: Double, distance: Double) {
        self.target = target; self.yaw = yaw; self.pitch = pitch; self.distance = distance
    }

    /// Default view: from behind the listening position, looking at the speaker wall, a little above.
    public static func defaultCamera(room: RoomDimensions) -> OrbitCamera {
        OrbitCamera(target: SIMD3(room.length / 2, room.width / 2, room.height * 0.4), yaw: 0.62, pitch: 0.55,
                    distance: 1.45 * max(room.length, room.width) + 0.6)
    }

    public var tanHalf: Double { tan(fovY / 2) }

    public var position: SIMD3<Double> {
        target + distance * SIMD3(cos(pitch) * cos(yaw), cos(pitch) * sin(yaw), sin(pitch))
    }
    public var forward: SIMD3<Double> { simd_normalize(target - position) }
    public var right: SIMD3<Double> { simd_normalize(simd_cross(forward, SIMD3(0, 0, 1))) }
    public var up: SIMD3<Double> { simd_cross(right, forward) }

    public mutating func orbit(dx: Double, dy: Double) {
        yaw -= dx * 0.008
        pitch = min(max(pitch + dy * 0.008, 0.06), 1.5)
    }

    public mutating func zoom(factor: Double, room: RoomDimensions) {
        let big = max(room.length, room.width, room.height)
        distance = min(max(distance * factor, 0.5 * big), 6 * big)
    }

    /// Ray through a normalised view point (0...1, origin top-left).
    public func ray(forNormalized n: SIMD2<Double>, aspect: Double) -> (origin: SIMD3<Double>, direction: SIMD3<Double>) {
        let u = (n.x * 2 - 1) * aspect * tanHalf
        let v = (1 - n.y * 2) * tanHalf
        return (position, simd_normalize(forward + right * u + up * v))
    }

    /// Projects a world point to normalised view coordinates; nil when behind the camera.
    public func project(_ p: SIMD3<Double>, aspect: Double) -> SIMD2<Double>? {
        let rel = p - position
        let z = simd_dot(rel, forward)
        guard z > 0.05 else { return nil }
        let x = simd_dot(rel, right) / (z * tanHalf * aspect)
        let y = simd_dot(rel, up) / (z * tanHalf)
        return SIMD2((x + 1) / 2, (1 - y) / 2)
    }
}

public enum RoomPicking {
    /// Slab intersection of a ray with the room box; returns (near, far) distances.
    public static func boxRange(origin o: SIMD3<Double>, direction d: SIMD3<Double>, min bmin: SIMD3<Double>, max bmax: SIMD3<Double>) -> (near: Double, far: Double)? {
        var tNear = -Double.infinity, tFar = Double.infinity
        for a in 0..<3 {
            if abs(d[a]) < 1e-12 {
                if o[a] < bmin[a] || o[a] > bmax[a] { return nil }
            } else {
                var t0 = (bmin[a] - o[a]) / d[a], t1 = (bmax[a] - o[a]) / d[a]
                if t0 > t1 { swap(&t0, &t1) }
                tNear = max(tNear, t0); tFar = min(tFar, t1)
            }
        }
        return tFar >= max(tNear, 0) ? (tNear, tFar) : nil
    }

    /// The inside surface the ray exits through (the surface the user sees behind the cut-away near walls).
    public static func surfaceHit(origin: SIMD3<Double>, direction: SIMD3<Double>, room: RoomDimensions) -> (point: SIMD3<Double>, face: RoomFace)? {
        guard let r = boxRange(origin: origin, direction: direction, min: .zero, max: SIMD3(room.length, room.width, room.height)) else { return nil }
        let p = origin + direction * r.far
        let dists: [(Double, RoomFace)] = [(p.x, .xMin), (room.length - p.x, .xMax), (p.y, .yMin), (room.width - p.y, .yMax), (p.z, .floor), (room.height - p.z, .ceiling)]
        let face = dists.min { $0.0 < $1.0 }!.1
        return (p, face)
    }

    public static func pick(origin: SIMD3<Double>, direction: SIMD3<Double>, scene: SimScene) -> PickResult {
        var best: (t: Double, result: PickResult)?
        func sphere(_ c: SIMD3<Double>, _ r: Double, _ result: PickResult) {
            let oc = origin - c
            let b = simd_dot(oc, direction)
            let disc = b * b - (simd_dot(oc, oc) - r * r)
            guard disc >= 0 else { return }
            let t = -b - disc.squareRoot()
            if t > 0, best == nil || t < best!.t { best = (t, result) }
        }
        for (i, s) in scene.speakers.enumerated() { sphere(SIMD3(s.x, s.y, scene.speakerHeight), 0.32, .speaker(i)) }
        sphere(SIMD3(scene.listener.x, scene.listener.y, scene.listenerHeight), 0.22, .listener)
        if let b = best { return b.result }
        if let h = surfaceHit(origin: origin, direction: direction, room: scene.room) { return .surface(point: h.point, face: h.face) }
        return .none
    }

    /// Point where the ray crosses the horizontal plane z = height.
    public static func groundPoint(origin: SIMD3<Double>, direction: SIMD3<Double>, height: Double) -> SIMD2<Double>? {
        guard abs(direction.z) > 1e-6 else { return nil }
        let t = (height - origin.z) / direction.z
        guard t > 0 else { return nil }
        let p = origin + direction * t
        return SIMD2(p.x, p.y)
    }
}
