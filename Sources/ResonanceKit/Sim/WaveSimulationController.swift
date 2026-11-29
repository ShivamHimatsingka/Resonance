import Foundation
import Metal
import MetalKit
import simd

/// Embedded Metal source (compiled at runtime: `swift build` does not produce a metallib).
enum AcousticWaveSimulationSource {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct Cell { float solid; float sigma; float beta; float pad; };

    struct SimParams {
        int nx; int ny; int nz;
        float lambda; float dt;
        float srcAmp; float srcSigma;
        int s0x; int s0y; int s0z;
        int s1x; int s1y; int s1z;
        int probeX; int probeY; int probeZ; int probeIndex;
        float energyDecay;
        float bx0; float bx1; float by0; float by1; float bz0; float bz1;
        int sourceCount;
    };

    inline float faceUpdate(device const Cell* cells, device const float* p, int m, int pl, bool hasM, bool hasP,
                            float uOld, constant SimParams& prm, float domM, float domP) {
        bool mAir = hasM && cells[m].solid < 0.5;
        bool pAir = hasP && cells[pl].solid < 0.5;
        if (mAir && pAir) {
            float a = 0.25 * (cells[m].sigma + cells[pl].sigma) * prm.dt;
            return ((1.0 - a) * uOld - prm.lambda * (p[pl] - p[m])) / (1.0 + a);
        }
        if (mAir) { return (hasP ? cells[pl].beta : domP) * p[m]; }     // wall on the + side
        if (pAir) { return -(hasM ? cells[m].beta : domM) * p[pl]; }    // wall on the - side
        return 0.0;
    }

    kernel void update_velocity(device const Cell* cells [[buffer(0)]],
                                device const float* p [[buffer(1)]],
                                device float* ux [[buffer(2)]],
                                device float* uy [[buffer(3)]],
                                device float* uz [[buffer(4)]],
                                constant SimParams& prm [[buffer(5)]],
                                uint3 gid [[thread_position_in_grid]]) {
        int i = int(gid.x), j = int(gid.y), k = int(gid.z);
        int nx = prm.nx, ny = prm.ny, nz = prm.nz;
        if (i <= nx && j < ny && k < nz) {
            int u = i + (nx + 1) * (j + ny * k);
            int m = (i > 0) ? (i - 1) + nx * (j + ny * k) : 0;
            int q = (i < nx) ? i + nx * (j + ny * k) : 0;
            ux[u] = faceUpdate(cells, p, m, q, i > 0, i < nx, ux[u], prm, prm.bx0, prm.bx1);
        }
        if (i < nx && j <= ny && k < nz) {
            int u = i + nx * (j + (ny + 1) * k);
            int m = (j > 0) ? i + nx * ((j - 1) + ny * k) : 0;
            int q = (j < ny) ? i + nx * (j + ny * k) : 0;
            uy[u] = faceUpdate(cells, p, m, q, j > 0, j < ny, uy[u], prm, prm.by0, prm.by1);
        }
        if (i < nx && j < ny && k <= nz) {
            int u = i + nx * (j + ny * k);
            int m = (k > 0) ? i + nx * (j + ny * (k - 1)) : 0;
            int q = (k < nz) ? i + nx * (j + ny * k) : 0;
            uz[u] = faceUpdate(cells, p, m, q, k > 0, k < nz, uz[u], prm, prm.bz0, prm.bz1);
        }
    }

    kernel void update_pressure(device const Cell* cells [[buffer(0)]],
                                device float* p [[buffer(1)]],
                                device const float* ux [[buffer(2)]],
                                device const float* uy [[buffer(3)]],
                                device const float* uz [[buffer(4)]],
                                device float* energy [[buffer(5)]],
                                device float* probe [[buffer(6)]],
                                constant SimParams& prm [[buffer(7)]],
                                uint3 gid [[thread_position_in_grid]]) {
        int i = int(gid.x), j = int(gid.y), k = int(gid.z);
        int nx = prm.nx, ny = prm.ny, nz = prm.nz;
        if (i >= nx || j >= ny || k >= nz) return;
        int idx = i + nx * (j + ny * k);
        if (cells[idx].solid > 0.5) { p[idx] = 0.0; return; }
        float div = (ux[(i + 1) + (nx + 1) * (j + ny * k)] - ux[i + (nx + 1) * (j + ny * k)])
                  + (uy[i + nx * ((j + 1) + (ny + 1) * k)] - uy[i + nx * (j + (ny + 1) * k)])
                  + (uz[i + nx * (j + ny * (k + 1))] - uz[idx]);
        float pn = p[idx] - prm.lambda * div;
        if (prm.srcAmp != 0.0) {
            float s2 = 2.0 * prm.srcSigma * prm.srcSigma;
            float d0 = float((i - prm.s0x) * (i - prm.s0x) + (j - prm.s0y) * (j - prm.s0y) + (k - prm.s0z) * (k - prm.s0z));
            pn += prm.srcAmp * exp(-d0 / s2);
            if (prm.sourceCount > 1) {
                float d1 = float((i - prm.s1x) * (i - prm.s1x) + (j - prm.s1y) * (j - prm.s1y) + (k - prm.s1z) * (k - prm.s1z));
                pn += prm.srcAmp * exp(-d1 / s2);
            }
        }
        p[idx] = pn;
        energy[idx] = energy[idx] * prm.energyDecay + pn * pn * (1.0 - prm.energyDecay);
        if (prm.probeIndex >= 0 && i == prm.probeX && j == prm.probeY && k == prm.probeZ) { probe[prm.probeIndex] = pn; }
    }

    struct DisplayParams {
        int nx; int ny; int nz; int mode;       // mode 0: live pressure, 1: sound-level map
        int plane; int slice;                   // plane 0: top (z = slice), 1: side (y = slice)
        float gain; float energyGain;
        float roomA; float roomB;               // metres along the two plane axes
        float dbRange; float dx;
        float viewW; float viewH;
    };

    struct VOut { float4 position [[position]]; float2 uv; };

    vertex VOut wave_vertex(uint vid [[vertex_id]]) {
        float2 p = float2((vid << 1) & 2, vid & 2);
        VOut o;
        o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
        o.uv = float2(p.x, 1.0 - p.y);
        return o;
    }

    inline int sliceIndex(constant DisplayParams& d, int a, int b) {
        return d.plane == 0 ? a + d.nx * (b + d.ny * d.slice) : a + d.nx * (d.slice + d.ny * b);
    }

    float sampleSlice(device const float* f, constant DisplayParams& d, float2 g) {
        float2 q = g - 0.5;
        int2 i0 = int2(floor(q));
        float2 w = q - float2(i0);
        int maxA = d.nx - 1;
        int maxB = (d.plane == 0 ? d.ny : d.nz) - 1;
        int a0 = clamp(i0.x, 0, maxA), a1 = clamp(i0.x + 1, 0, maxA);
        int b0 = clamp(i0.y, 0, maxB), b1 = clamp(i0.y + 1, 0, maxB);
        float top = mix(f[sliceIndex(d, a0, b0)], f[sliceIndex(d, a1, b0)], w.x);
        float bot = mix(f[sliceIndex(d, a0, b1)], f[sliceIndex(d, a1, b1)], w.x);
        return mix(top, bot, w.y);
    }

    inline Cell cellAt(device const Cell* cells, constant DisplayParams& d, float2 g) {
        int maxB = (d.plane == 0 ? d.ny : d.nz) - 1;
        int a = clamp(int(g.x), 0, d.nx - 1);
        int b = clamp(int(g.y), 0, maxB);
        return cells[sliceIndex(d, a, b)];
    }

    float3 srgb2lin(float3 c) { return pow(c, float3(2.2)); }

    float3 levelColor(float t) {
        float3 bg = srgb2lin(float3(11.0, 14.0, 20.0) / 255.0);
        float3 blue = srgb2lin(float3(0.10, 0.25, 0.95));
        float3 cyan = srgb2lin(float3(0.05, 0.85, 1.0));
        float3 amber = srgb2lin(float3(1.0, 0.70, 0.10));
        float3 crimson = srgb2lin(float3(1.0, 0.10, 0.20));
        float3 c = mix(bg, blue, smoothstep(0.0, 0.25, t));
        c = mix(c, cyan, smoothstep(0.25, 0.5, t));
        c = mix(c, amber, smoothstep(0.5, 0.75, t));
        c = mix(c, crimson, smoothstep(0.75, 1.0, t));
        return c * (1.0 + 0.8 * max(t - 0.9, 0.0) * 10.0);
    }

    fragment float4 wave_fragment(VOut in [[stage_in]],
                                  device const float* p [[buffer(0)]],
                                  device const float* energy [[buffer(1)]],
                                  device const Cell* cells [[buffer(2)]],
                                  constant DisplayParams& d [[buffer(3)]]) {
        float planeB = d.plane == 0 ? float(d.ny) : float(d.nz);
        float2 g = float2(in.uv.x * float(d.nx), (d.plane == 0 ? in.uv.y : 1.0 - in.uv.y) * planeB);
        float3 bg = srgb2lin(float3(11.0, 14.0, 20.0) / 255.0);
        float3 col = bg;
        Cell c = cellAt(cells, d, g);
        bool solid = c.solid > 0.5;
        if (!solid) {
            if (d.mode == 0) {
                float v = clamp(sampleSlice(p, d, g) * d.gain, -1.5, 1.5);
                float3 cyan = srgb2lin(float3(0.05, 0.85, 1.0));
                float3 blue = srgb2lin(float3(0.10, 0.25, 0.95));
                float3 amber = srgb2lin(float3(1.0, 0.70, 0.10));
                float3 crimson = srgb2lin(float3(1.0, 0.10, 0.20));
                if (v >= 0.0) {
                    col = mix(bg, amber, smoothstep(0.0, 0.55, v));
                    col = mix(col, crimson, smoothstep(0.55, 1.0, v));
                    col *= 1.0 + 0.9 * max(v - 0.8, 0.0);
                } else {
                    float a = -v;
                    col = mix(bg, blue, smoothstep(0.0, 0.5, a));
                    col = mix(col, cyan, smoothstep(0.5, 1.0, a));
                    col *= 1.0 + 0.9 * max(a - 0.8, 0.0);
                }
            } else {
                float e = max(sampleSlice(energy, d, g), 0.0) * d.energyGain;     // 1.0 = loudest point in the room
                float db = 10.0 * log10(max(e, 1e-8));
                col = levelColor(clamp(1.0 + db / d.dbRange, 0.0, 1.0));
            }
            if (c.sigma > 300.0) col = mix(col, srgb2lin(float3(0.10, 0.65, 0.55)), 0.35);   // porous absorber
        } else {
            col = srgb2lin(float3(0.22, 0.26, 0.34));
        }
        // faint 0.5 m grid
        float2 room = float2(in.uv.x * d.roomA, in.uv.y * d.roomB);
        float2 f = fract(room / 0.5);
        float2 dist = min(f, 1.0 - f) * 0.5;
        float pixelM = d.roomA / max(d.viewW, 1.0);
        float line = 1.0 - smoothstep(0.0, 1.3 * pixelM, min(dist.x, dist.y));
        if (!solid) col += srgb2lin(float3(0.25, 0.45, 0.65)) * line * 0.07;
        // crisp edges of obstacles
        bool edge = false;
        for (int k = 0; k < 4; k++) {
            float2 o = k == 0 ? float2(1, 0) : (k == 1 ? float2(-1, 0) : (k == 2 ? float2(0, 1) : float2(0, -1)));
            Cell n = cellAt(cells, d, g + o * 1.2);
            if ((n.solid > 0.5) != solid) edge = true;
        }
        if (edge) col = srgb2lin(float3(0.62, 0.72, 0.85));
        return float4(col, 1.0);
    }
    """
}

struct SimParams {
    var nx: Int32 = 0, ny: Int32 = 0, nz: Int32 = 0
    var lambda: Float = SimConstants.courant
    var dt: Float = 0
    var srcAmp: Float = 0
    var srcSigma: Float = 1.0
    var s0x: Int32 = 0, s0y: Int32 = 0, s0z: Int32 = 0
    var s1x: Int32 = 0, s1y: Int32 = 0, s1z: Int32 = 0
    var probeX: Int32 = 0, probeY: Int32 = 0, probeZ: Int32 = 0, probeIndex: Int32 = -1
    var energyDecay: Float = 0.9995
    var bx0: Float = 0, bx1: Float = 0, by0: Float = 0, by1: Float = 0, bz0: Float = 0, bz1: Float = 0
    var sourceCount: Int32 = 1
}

struct DisplayParams {
    var nx: Int32 = 0, ny: Int32 = 0, nz: Int32 = 0, mode: Int32 = 0
    var plane: Int32 = 0, slice: Int32 = 0
    var gain: Float = 1, energyGain: Float = 1
    var roomA: Float = 1, roomB: Float = 1
    var dbRange: Float = 40, dx: Float = 0.04
    var viewW: Float = 1, viewH: Float = 1
}

/// Compiled compute/render pipelines shared by the live view and offline simulations.
final class FDTDPipelines {
    let velocity: MTLComputePipelineState
    let pressure: MTLComputePipelineState
    let render: MTLRenderPipelineState

    init(device: MTLDevice) throws {
        let library = try device.makeLibrary(source: AcousticWaveSimulationSource.source, options: nil)
        velocity = try device.makeComputePipelineState(function: library.makeFunction(name: "update_velocity")!)
        pressure = try device.makeComputePipelineState(function: library.makeFunction(name: "update_pressure")!)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "wave_vertex")
        desc.fragmentFunction = library.makeFunction(name: "wave_fragment")
        desc.colorAttachments[0].pixelFormat = .rgba16Float
        render = try device.makeRenderPipelineState(descriptor: desc)
    }
}

/// GPU buffers and stepping for one voxelised room.
final class FDTDEngine3D {
    let device: MTLDevice
    let pipelines: FDTDPipelines
    let grid: SimGrid3D
    let cells: MTLBuffer, p: MTLBuffer, ux: MTLBuffer, uy: MTLBuffer, uz: MTLBuffer, energy: MTLBuffer, probe: MTLBuffer
    let probeCapacity: Int
    private(set) var stepCount = 0

    init?(device: MTLDevice, pipelines: FDTDPipelines, grid: SimGrid3D, probeCapacity: Int = 1) {
        self.device = device
        self.pipelines = pipelines
        self.grid = grid
        self.probeCapacity = max(1, probeCapacity)
        let f = MemoryLayout<Float>.stride
        let n = grid.cellCount
        guard let c = device.makeBuffer(length: n * MemoryLayout<SimCell>.stride, options: .storageModeShared),
              let p = device.makeBuffer(length: n * f, options: .storageModeShared),
              let ux = device.makeBuffer(length: (grid.nx + 1) * grid.ny * grid.nz * f, options: .storageModeShared),
              let uy = device.makeBuffer(length: grid.nx * (grid.ny + 1) * grid.nz * f, options: .storageModeShared),
              let uz = device.makeBuffer(length: grid.nx * grid.ny * (grid.nz + 1) * f, options: .storageModeShared),
              let e = device.makeBuffer(length: n * f, options: .storageModeShared),
              let pr = device.makeBuffer(length: self.probeCapacity * f, options: .storageModeShared) else { return nil }
        (cells, self.p, self.ux, self.uy, self.uz, energy, probe) = (c, p, ux, uy, uz, e, pr)
        grid.cells.withUnsafeBytes { memcpy(c.contents(), $0.baseAddress!, $0.count) }
        reset()
    }

    func reset() {
        for b in [p, ux, uy, uz, energy, probe] { memset(b.contents(), 0, b.length) }
        stepCount = 0
    }

    /// Encodes `count` leapfrog steps. `source` returns the per-step injection amplitude.
    func encode(steps count: Int, into cmd: MTLCommandBuffer, sources: [SIMD3<Int>], probeCell: SIMD3<Int>?,
                source: (Int) -> Float) {
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        let tg = MTLSize(width: 8, height: 8, depth: 4)
        let faces = MTLSize(width: grid.nx + 1, height: grid.ny + 1, depth: grid.nz + 1)
        let cellsSize = MTLSize(width: grid.nx, height: grid.ny, depth: grid.nz)
        let fb = grid.faceBeta
        for _ in 0..<count {
            var prm = SimParams()
            prm.nx = Int32(grid.nx); prm.ny = Int32(grid.ny); prm.nz = Int32(grid.nz)
            prm.dt = Float(grid.dt)
            prm.srcAmp = source(stepCount)
            if let s = sources.first { prm.s0x = Int32(s.x); prm.s0y = Int32(s.y); prm.s0z = Int32(s.z) }
            if sources.count > 1 { prm.s1x = Int32(sources[1].x); prm.s1y = Int32(sources[1].y); prm.s1z = Int32(sources[1].z) }
            prm.sourceCount = Int32(sources.count)
            if let pc = probeCell, stepCount < probeCapacity {
                prm.probeX = Int32(pc.x); prm.probeY = Int32(pc.y); prm.probeZ = Int32(pc.z); prm.probeIndex = Int32(stepCount)
            }
            prm.bx0 = fb[0]; prm.bx1 = fb[1]; prm.by0 = fb[2]; prm.by1 = fb[3]; prm.bz0 = fb[4]; prm.bz1 = fb[5]
            enc.setComputePipelineState(pipelines.velocity)
            enc.setBuffer(cells, offset: 0, index: 0)
            enc.setBuffer(p, offset: 0, index: 1)
            enc.setBuffer(ux, offset: 0, index: 2)
            enc.setBuffer(uy, offset: 0, index: 3)
            enc.setBuffer(uz, offset: 0, index: 4)
            enc.setBytes(&prm, length: MemoryLayout<SimParams>.stride, index: 5)
            enc.dispatchThreads(faces, threadsPerThreadgroup: tg)
            enc.setComputePipelineState(pipelines.pressure)
            enc.setBuffer(cells, offset: 0, index: 0)
            enc.setBuffer(p, offset: 0, index: 1)
            enc.setBuffer(ux, offset: 0, index: 2)
            enc.setBuffer(uy, offset: 0, index: 3)
            enc.setBuffer(uz, offset: 0, index: 4)
            enc.setBuffer(energy, offset: 0, index: 5)
            enc.setBuffer(probe, offset: 0, index: 6)
            enc.setBytes(&prm, length: MemoryLayout<SimParams>.stride, index: 7)
            enc.dispatchThreads(cellsSize, threadsPerThreadgroup: tg)
            stepCount += 1
        }
        enc.endEncoding()
    }
}

/// Excitation signals. Both are zero-mean so a closed rigid room never accumulates static pressure.
public enum WaveExcitation: Equatable {
    /// Periodic Ricker wavelets (≈ 280 Hz) so wavefronts and reflections are visible.
    case pulses
    /// Continuous sine at a room-mode frequency to reveal standing-wave antinodes and nodes.
    case tone(Double)
}

public enum WaveDisplayMode: Int { case live = 0, levelMap = 1 }
public enum WaveSliceMode: Int { case top = 0, side = 1 }

enum SimSource {
    /// Ricker wavelet value at time t (centre frequency f0, delayed by 1.3/f0).
    static func ricker(t: Double, f0: Double) -> Double {
        let a = Double.pi * f0 * (t - 1.3 / f0)
        return (1 - 2 * a * a) * exp(-a * a)
    }

    static func amplitude(_ e: WaveExcitation, step: Int, dt: Double) -> Float {
        let t = Double(step) * dt
        switch e {
        case .tone(let f):
            let ramp = min(1, t / 0.05)
            return Float(0.05 * ramp * sin(2 * Double.pi * f * t))
        case .pulses:
            return Float(0.4 * ricker(t: t.truncatingRemainder(dividingBy: 0.5), f0: 280))
        }
    }
}

/// Live 3-D room acoustics on the GPU: staggered pressure/velocity FDTD with real wall admittance and
/// porous absorbers, rendered as a horizontal or vertical slice through the room.
public final class WaveSimulationController: NSObject, MTKViewDelegate {
    public let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipelines: FDTDPipelines
    private var engine: FDTDEngine3D

    public private(set) var grid: SimGrid3D
    public var scene: SimScene { didSet { sceneChanged(old: oldValue) } }
    /// Statistical absorption of the room's surfaces (derived from the measured RT60 when available).
    public var baseAlpha: Double { didSet { if abs(baseAlpha - oldValue) > 1e-4 { rebuild() } } }
    public var excitation: WaveExcitation = .pulses { didSet { if excitation != oldValue { resetField() } } }
    public var displayMode: WaveDisplayMode = .live
    public var sliceMode: WaveSliceMode = .top
    /// Slice position: fraction of room height (top view) or width (side view), 0...1.
    public var sliceFraction = 0.5
    public var isPaused = false
    public var stepsPerFrame = 80
    public var brightness: Float = 1
    public var dbRange: Float = 40
    private var autoGain: Float = 2, autoEnergyGain: Float = 4
    private var holdP: Float = 0, holdE: Float = 0
    private var frameCount = 0

    /// Seconds of simulated time per second of wall-clock time at 60 fps.
    public var timeScale: Double { Double(stepsPerFrame) * 60 * grid.dt }

    public init?(scene: SimScene, baseAlpha: Double = 0.12) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let pipelines = try? FDTDPipelines(device: device) else { return nil }
        let g = SimGrid3D(scene: scene, baseAlpha: baseAlpha)
        guard let engine = FDTDEngine3D(device: device, pipelines: pipelines, grid: g) else { return nil }
        self.device = device; self.queue = queue; self.pipelines = pipelines
        self.scene = scene; self.baseAlpha = baseAlpha; self.grid = g; self.engine = engine
        super.init()
    }

    private func sceneChanged(old: SimScene) {
        if old.items != scene.items || old.length != scene.length || old.width != scene.width || old.height != scene.height { rebuild() }
    }

    private func rebuild() {
        grid = SimGrid3D(scene: scene, baseAlpha: baseAlpha)
        if let e = FDTDEngine3D(device: device, pipelines: pipelines, grid: grid) { engine = e }
        resetGain()
    }

    public func resetField() {
        engine.reset()
        resetGain()
    }

    private func resetGain() { autoGain = 20; autoEnergyGain = 20; holdP = 0; holdE = 0 }

    // MARK: Geometry for the SwiftUI overlay (view = the slice plane, normalised 0...1, origin top-left)

    /// Aspect ratio (width/height) of the visible slice.
    public var aspectRatio: Double { sliceMode == .top ? scene.length / scene.width : scene.length / scene.height }

    /// Room x/y (top view) or x/z (side view) → normalised view coordinates.
    public func normalizedPoint(forRoom p: SIMD2<Double>) -> SIMD2<Double> {
        sliceMode == .top ? SIMD2(p.x / scene.length, p.y / scene.width) : SIMD2(p.x / scene.length, 1 - p.y / scene.height)
    }

    public func roomPoint(forNormalized n: SIMD2<Double>) -> SIMD2<Double> {
        sliceMode == .top ? SIMD2(n.x * scene.length, n.y * scene.width) : SIMD2(n.x * scene.length, (1 - n.y) * scene.height)
    }

    /// Height (top view) or y position (side view) of the slice plane in metres.
    public var slicePosition: Double { sliceMode == .top ? sliceFraction * scene.height : sliceFraction * scene.width }

    // MARK: MTKViewDelegate

    public func configure(_ view: MTKView) {
        view.device = device
        view.delegate = self
        view.colorPixelFormat = .rgba16Float
        view.framebufferOnly = true
        view.preferredFramesPerSecond = 60
        view.clearColor = MTLClearColor(red: 0.003, green: 0.004, blue: 0.007, alpha: 1)
        if let layer = view.layer as? CAMetalLayer {
            layer.wantsExtendedDynamicRangeContent = true
            layer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB)
        }
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    private var sourceCells: [SIMD3<Int>] {
        scene.speakers.map { grid.cell(for: SIMD3($0.x, $0.y, scene.speakerHeight)) }
    }

    public func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable, let pass = view.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer() else { return }
        if !isPaused {
            let exc = excitation, dt = grid.dt
            engine.encode(steps: stepsPerFrame, into: cmd, sources: sourceCells, probeCell: nil) { SimSource.amplitude(exc, step: $0, dt: dt) }
        }
        pass.colorAttachments[0].loadAction = .clear
        if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
            enc.setRenderPipelineState(pipelines.render)
            var d = DisplayParams()
            d.nx = Int32(grid.nx); d.ny = Int32(grid.ny); d.nz = Int32(grid.nz)
            d.mode = Int32(displayMode.rawValue)
            d.plane = Int32(sliceMode.rawValue)
            let count = sliceMode == .top ? grid.nz : grid.ny
            d.slice = Int32(min(max(Int(sliceFraction * Double(count)), 0), count - 1))
            d.gain = autoGain * brightness
            d.energyGain = autoEnergyGain * brightness
            d.roomA = Float(scene.length)
            d.roomB = Float(sliceMode == .top ? scene.width : scene.height)
            d.dbRange = dbRange; d.dx = Float(grid.dx)
            d.viewW = Float(view.drawableSize.width); d.viewH = Float(view.drawableSize.height)
            enc.setFragmentBuffer(engine.p, offset: 0, index: 0)
            enc.setFragmentBuffer(engine.energy, offset: 0, index: 1)
            enc.setFragmentBuffer(engine.cells, offset: 0, index: 2)
            enc.setFragmentBytes(&d, length: MemoryLayout<DisplayParams>.stride, index: 3)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }
        cmd.present(drawable)
        frameCount += 1
        if frameCount % 5 == 0 {
            let exclude = sourceCells
            cmd.addCompletedHandler { [weak self] _ in self?.updateAutoGain(exclude: exclude) }
        }
        cmd.commit()
    }

    /// Keeps the colour scale sensible: peak-hold with slow release, ignoring the hot spots at the speakers.
    private func updateAutoGain(exclude: [SIMD3<Int>]) {
        let g = grid
        let p = engine.p.contents().bindMemory(to: Float.self, capacity: g.cellCount)
        let e = engine.energy.contents().bindMemory(to: Float.self, capacity: g.cellCount)
        var maxP: Float = 1e-6, maxE: Float = 1e-9
        for k in 0..<g.nz {
            for j in 0..<g.ny {
                for i in 0..<g.nx {
                    if exclude.contains(where: { abs($0.x - i) < 5 && abs($0.y - j) < 5 && abs($0.z - k) < 5 }) { continue }
                    let idx = g.index(i, j, k)
                    maxP = max(maxP, abs(p[idx]))
                    maxE = max(maxE, e[idx])
                }
            }
        }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.holdP = max(maxP, self.holdP * 0.97)
            self.holdE = max(maxE, self.holdE * 0.97)
            let tp = min(max(0.9 / self.holdP, 1e-4), 1e5)
            let te = min(max(1 / self.holdE, 1e-4), 1e12)
            self.autoGain = tp < self.autoGain ? tp : min(tp, self.autoGain * 1.6)
            self.autoEnergyGain = te < self.autoEnergyGain ? te : min(te, self.autoEnergyGain * 1.6)
        }
    }

    // MARK: Offline simulation of the response at the listener

    /// Runs a broadband pulse through `scene` and returns the simulated response at the listener (relative dB).
    /// Blocks until the GPU is done: call it off the main thread.
    public func simulateResponse(scene: SimScene, baseAlpha: Double, seconds: Double = 0.7) -> FrequencyResponse? {
        let g = SimGrid3D(scene: scene, baseAlpha: baseAlpha)
        let steps = Int(seconds / g.dt)
        guard let eng = FDTDEngine3D(device: device, pipelines: pipelines, grid: g, probeCapacity: steps),
              let q = device.makeCommandQueue() else { return nil }
        let sources = scene.speakers.map { g.cell(for: SIMD3($0.x, $0.y, scene.speakerHeight)) }
        let probe = g.cell(for: SIMD3(scene.listener.x, scene.listener.y, scene.listenerHeight))
        let dt = g.dt
        var injected = [Float](repeating: 0, count: steps)
        var done = 0
        while done < steps {
            let chunk = min(1500, steps - done)
            guard let cmd = q.makeCommandBuffer() else { return nil }
            let base = done
            eng.encode(steps: chunk, into: cmd, sources: sources, probeCell: probe) { step in
                let s = Float(SimSource.ricker(t: Double(step) * dt, f0: 180))
                if step < injected.count { injected[step] = s }
                return s * 0.4
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            done = base + chunk
        }
        let samples = Array(UnsafeBufferPointer(start: eng.probe.contents().bindMemory(to: Float.self, capacity: steps), count: steps))
        return SimResponse.compute(probe: samples, source: injected, dt: dt)
    }

    /// Runs steps synchronously on the live engine and reports the pressure range (tests/diagnostics).
    public func runForTesting(steps: Int) -> (maxAbs: Float, hasNaN: Bool) {
        guard let cmd = queue.makeCommandBuffer() else { return (0, false) }
        let exc = excitation, dt = grid.dt
        engine.encode(steps: steps, into: cmd, sources: sourceCells, probeCell: nil) { SimSource.amplitude(exc, step: $0, dt: dt) }
        cmd.commit()
        cmd.waitUntilCompleted()
        let p = engine.p.contents().bindMemory(to: Float.self, capacity: grid.cellCount)
        var m: Float = 0
        var nan = false
        for i in 0..<grid.cellCount { if p[i].isNaN { nan = true } else { m = max(m, abs(p[i])) } }
        return (m, nan)
    }

    /// Runs the engine for `steps` with the CPU-reference source and returns the final pressure field (GPU/CPU comparison).
    func runPressureField(grid g: SimGrid3D, steps: Int, sources: [SIMD3<Int>], amplitude: @escaping (Int) -> Float) -> [Float]? {
        guard let eng = FDTDEngine3D(device: device, pipelines: pipelines, grid: g), let cmd = queue.makeCommandBuffer() else { return nil }
        eng.encode(steps: steps, into: cmd, sources: sources, probeCell: nil, source: amplitude)
        cmd.commit()
        cmd.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: eng.p.contents().bindMemory(to: Float.self, capacity: g.cellCount), count: g.cellCount))
    }
}

/// Turns the probe signal of an offline run into a response curve, dividing out the source wavelet.
public enum SimResponse {
    public static func compute(probe: [Float], source: [Float], dt: Double) -> FrequencyResponse {
        let n = probe.count
        guard n > 64 else { return FrequencyResponse(db: [Double](repeating: 0, count: FrequencyGrid.count)) }
        let fs = 1 / dt
        let size = DSPMath.nextPowerOfTwo(max(1 << 15, n * 2))
        func spectrum(_ x: [Float], taper: Bool) -> [Double] {
            var d = x.map { Double($0) }
            if taper {
                let start = Int(Double(n) * 0.6)
                for i in start..<n { d[i] *= 0.5 * (1 + cos(Double.pi * Double(i - start) / Double(n - start))) }
            }
            let (re, im) = FFT.shared(size: size).forward(d)
            return (0...(size / 2)).map { re[$0] * re[$0] + im[$0] * im[$0] }
        }
        let ps = spectrum(probe, taper: true)
        let qs = spectrum(source, taper: false)
        let qMax = qs.max() ?? 1
        let ratio = zip(ps, qs).map { $1 > qMax * 1e-4 ? $0 / $1 : 0 }
        var power = ResponseAnalyzer.mapToGrid(bins: ratio.map { max($0, 1e-30) }, binHz: fs / Double(size))
        // Reference: mean level 60–300 Hz.
        let lo = FrequencyGrid.index(nearest: 60), hi = FrequencyGrid.index(nearest: 300)
        let ref = power[lo...hi].map { Num.db(power: $0) }.reduce(0, +) / Double(hi - lo + 1)
        power = power.map { $0 * pow(10, -ref / 10) }
        // Outside the wavelet's band the ratio is meaningless: hold the edge values.
        var db = power.map { Num.db(power: $0) }
        let first = FrequencyGrid.index(nearest: 28), last = FrequencyGrid.index(nearest: 420)
        for i in 0..<first { db[i] = db[first] }
        for i in (last + 1)..<db.count { db[i] = db[last] }
        return FrequencyResponse(db: db)
    }
}
