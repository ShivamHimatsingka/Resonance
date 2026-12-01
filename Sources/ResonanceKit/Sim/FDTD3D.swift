import Foundation
import simd

public enum SimConstants {
    /// Courant number c·dt/dx for the 3-D staggered scheme (stability limit is 1/√3 ≈ 0.577).
    public static let courant: Float = 0.55
}

/// One voxel: rigid obstacle flag, porous damping and (for obstacles) surface admittance. Layout matches the Metal struct.
public struct SimCell {
    public var solid: Float
    public var sigma: Float
    public var beta: Float
    public var pad: Float = 0
    public init(solid: Float, sigma: Float, beta: Float) { self.solid = solid; self.sigma = sigma; self.beta = beta }
}

/// Voxelised room: cell-centred pressure grid with exact room extents, walls on the outer faces.
public struct SimGrid3D {
    public let nx: Int, ny: Int, nz: Int
    public let dx: Double
    public var cells: [SimCell]
    /// Admittance of the six room faces: x0, x1, y0, y1, z0, z1.
    public var faceBeta: [Float]
    public let roomLength: Double, roomWidth: Double, roomHeight: Double

    public var cellCount: Int { nx * ny * nz }
    public var dt: Double { Double(SimConstants.courant) * dx / Acoustics.speedOfSound }
    /// Highest frequency the grid resolves well (about 8 cells per wavelength).
    public var maxFrequency: Double { Acoustics.speedOfSound / (8 * dx) }

    public init(scene: SimScene, baseAlpha: Double, targetLongCells: Int = 64) {
        roomLength = scene.length; roomWidth = scene.width; roomHeight = scene.height
        let longest = max(scene.length, scene.width, scene.height)
        dx = longest / Double(targetLongCells)
        nx = max(8, Int((scene.length / dx).rounded()))
        ny = max(8, Int((scene.width / dx).rounded()))
        nz = max(8, Int((scene.height / dx).rounded()))
        cells = [SimCell](repeating: SimCell(solid: 0, sigma: 0, beta: 0), count: nx * ny * nz)
        let beta = Float(BoundaryAdmittance.beta(forStatisticalAlpha: baseAlpha))
        faceBeta = [Float](repeating: beta, count: 6)
        for item in scene.items { rasterize(item) }
    }

    public func index(_ i: Int, _ j: Int, _ k: Int) -> Int { i + nx * (j + ny * k) }

    /// RGBA8 volume for the renderer: R = smoothed obstacle occupancy (solid or porous; a 3×3×3 box blur so
    /// surfaces and normals are smooth), G = material id of the obstacle voxel.
    /// ids: 1 wood desk, 2 glass, 3 panel / cloud, 4 bass trap, 5 curtain, 6 sofa.
    public func materialVolume() -> [UInt8] {
        var ids = [UInt8](repeating: 0, count: cellCount)
        var occ = [Float](repeating: 0, count: cellCount)
        for (i, c) in cells.enumerated() {
            var id: UInt8 = 0
            if c.solid > 0.5 { id = c.beta >= 0.045 ? 2 : 1 }
            else if c.sigma > 300 { id = c.sigma >= 8000 ? 5 : (c.sigma >= 3000 ? 3 : (c.sigma >= 1500 ? 6 : 4)) }
            ids[i] = id
            occ[i] = id != 0 ? 1 : 0
        }
        var out = [UInt8](repeating: 0, count: cellCount * 4)
        for k in 0..<nz { for j in 0..<ny { for i in 0..<nx {
            var sum: Float = 0
            for dk in -1...1 { for dj in -1...1 { for di in -1...1 {
                let a = min(max(i + di, 0), nx - 1), b = min(max(j + dj, 0), ny - 1), c = min(max(k + dk, 0), nz - 1)
                sum += occ[index(a, b, c)]
            } } }
            let idx = index(i, j, k)
            out[4 * idx] = UInt8(min(255, (sum / 27 * 255).rounded()))
            out[4 * idx + 1] = ids[idx]
        } } }
        return out
    }

    public func cell(for p: SIMD3<Double>) -> SIMD3<Int> {
        SIMD3(min(max(Int(p.x / dx), 0), nx - 1), min(max(Int(p.y / dx), 0), ny - 1), min(max(Int(p.z / dx), 0), nz - 1))
    }

    private func range(_ lo: Double, _ hi: Double, _ n: Int) -> Range<Int> {
        var a = Int((lo / dx - 0.5).rounded(.up)), b = Int((hi / dx - 0.5).rounded(.down)) + 1
        a = min(max(a, 0), n - 1)
        b = min(max(b, a + 1), n)
        return a..<b
    }

    private mutating func rasterize(_ item: SimItem) {
        func fill(_ i: Int, _ j: Int, _ k: Int) {
            let idx = index(i, j, k)
            if item.kind.isSolid {
                cells[idx] = SimCell(solid: 1, sigma: 0, beta: Float(item.kind.solidBeta))
            } else if cells[idx].solid < 0.5 {
                cells[idx].sigma = max(cells[idx].sigma, Float(item.kind.sigma))
            }
        }
        let kr = range(item.z0, item.z1, nz)
        if item.kind == .bassTrap {
            let cx = item.center.x < roomLength / 2 ? 0.0 : roomLength
            let cy = item.center.y < roomWidth / 2 ? 0.0 : roomWidth
            for j in 0..<ny {
                for i in 0..<nx {
                    let x = (Double(i) + 0.5) * dx, y = (Double(j) + 0.5) * dx
                    if abs(x - cx) + abs(y - cy) <= item.size.x { for k in kr { fill(i, j, k) } }
                }
            }
            return
        }
        let ir = range(item.center.x - item.size.x / 2, item.center.x + item.size.x / 2, nx)
        let jr = range(item.center.y - item.size.y / 2, item.center.y + item.size.y / 2, ny)
        for k in kr { for j in jr { for i in ir { fill(i, j, k) } } }
    }
}

/// CPU reference of the staggered pressure/velocity scheme the Metal kernels run. Used by the tests to
/// verify stability, mode frequencies, boundary absorption and GPU agreement.
///
///   u_t = −c ∇p − σ u         (friction on particle velocity inside absorbers)
///   p_t = −c ∇·u + q          (u is velocity scaled by ρc, so walls are u_n = β p)
public final class FDTD3DReference {
    public let grid: SimGrid3D
    private let lambda = SimConstants.courant
    private let dtf: Float
    public private(set) var p: [Float]
    private var ux: [Float], uy: [Float], uz: [Float]

    public init(grid: SimGrid3D) {
        self.grid = grid
        dtf = Float(grid.dt)
        p = [Float](repeating: 0, count: grid.cellCount)
        ux = [Float](repeating: 0, count: (grid.nx + 1) * grid.ny * grid.nz)
        uy = [Float](repeating: 0, count: grid.nx * (grid.ny + 1) * grid.nz)
        uz = [Float](repeating: 0, count: grid.nx * grid.ny * (grid.nz + 1))
    }

    public func pressure(at c: SIMD3<Int>) -> Float { p[grid.index(c.x, c.y, c.z)] }

    private func face(_ m: Int, _ pl: Int, hasM: Bool, hasP: Bool, uOld: Float, domM: Float, domP: Float) -> Float {
        let mAir = hasM && grid.cells[m].solid < 0.5
        let pAir = hasP && grid.cells[pl].solid < 0.5
        if mAir && pAir {
            let a = 0.25 * (grid.cells[m].sigma + grid.cells[pl].sigma) * dtf
            return ((1 - a) * uOld - lambda * (p[pl] - p[m])) / (1 + a)
        }
        if mAir { return (hasP ? grid.cells[pl].beta : domP) * p[m] }
        if pAir { return -(hasM ? grid.cells[m].beta : domM) * p[pl] }
        return 0
    }

    public func step(source: Float = 0, at sources: [SIMD3<Int>] = []) {
        let nx = grid.nx, ny = grid.ny, nz = grid.nz
        let fb = grid.faceBeta
        for k in 0..<nz { for j in 0..<ny { for i in 0...nx {
            let u = i + (nx + 1) * (j + ny * k)
            ux[u] = face(i > 0 ? grid.index(i - 1, j, k) : 0, i < nx ? grid.index(i, j, k) : 0, hasM: i > 0, hasP: i < nx, uOld: ux[u], domM: fb[0], domP: fb[1])
        } } }
        for k in 0..<nz { for j in 0...ny { for i in 0..<nx {
            let u = i + nx * (j + (ny + 1) * k)
            uy[u] = face(j > 0 ? grid.index(i, j - 1, k) : 0, j < ny ? grid.index(i, j, k) : 0, hasM: j > 0, hasP: j < ny, uOld: uy[u], domM: fb[2], domP: fb[3])
        } } }
        for k in 0...nz { for j in 0..<ny { for i in 0..<nx {
            let u = i + nx * (j + ny * k)
            uz[u] = face(k > 0 ? grid.index(i, j, k - 1) : 0, k < nz ? grid.index(i, j, k) : 0, hasM: k > 0, hasP: k < nz, uOld: uz[u], domM: fb[4], domP: fb[5])
        } } }
        for k in 0..<nz { for j in 0..<ny { for i in 0..<nx {
            let idx = grid.index(i, j, k)
            if grid.cells[idx].solid > 0.5 { p[idx] = 0; continue }
            let div = (ux[(i + 1) + (nx + 1) * (j + ny * k)] - ux[i + (nx + 1) * (j + ny * k)])
                + (uy[i + nx * ((j + 1) + (ny + 1) * k)] - uy[i + nx * (j + (ny + 1) * k)])
                + (uz[i + nx * (j + ny * (k + 1))] - uz[idx])
            p[idx] -= lambda * div
        } } }
        if source != 0 {
            // Gaussian (σ = 1 cell) monopole injection, identical to the GPU kernel.
            for s in sources {
                for k in max(0, s.z - 6)...min(nz - 1, s.z + 6) {
                    for j in max(0, s.y - 6)...min(ny - 1, s.y + 6) {
                        for i in max(0, s.x - 6)...min(nx - 1, s.x + 6) {
                            let d2 = Float((i - s.x) * (i - s.x) + (j - s.y) * (j - s.y) + (k - s.z) * (k - s.z))
                            let idx = grid.index(i, j, k)
                            if grid.cells[idx].solid < 0.5 { p[idx] += source * exp(-d2 / 2) }
                        }
                    }
                }
            }
        }
    }
}
