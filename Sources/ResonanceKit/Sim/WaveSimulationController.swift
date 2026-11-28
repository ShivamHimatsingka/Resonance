import Foundation
import Metal
import MetalKit
import simd

/// Embedded Metal source (compiled at runtime: `swift build` does not produce a metallib).
enum AcousticWaveSimulationSource {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct SimParams {
        int width;
        int height;
        float lambda2;      // (c dt / dx)^2
        float energyDecay;
        float2 src0;        // source centres in cells
        float2 src1;
        float srcAmp;
        float srcRadius;    // gaussian sigma in cells
        float dt;           // seconds per step
        float pad;
    };

    struct DisplayParams {
        float gain;
        float energyGain;
        int mode;           // 0 live pressure, 1 steady-state energy
        float dx;
        float2 cropOrigin;  // grid cells
        float2 cropSize;
        float2 roomOrigin;  // grid cell of the room's (0,0)
        float2 viewSize;    // pixels
    };

    float neighbour(texture2d<float, access::read> p, texture2d<float, access::read> mat,
                    int2 q, int2 size, float centre) {
        if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) return centre;
        uint2 u = uint2(q);
        if (mat.read(u).r > 0.5) return centre;   // rigid boundary: zero normal gradient
        return p.read(u).r;
    }

    kernel void fdtd_step(texture2d<float, access::read> pPrev [[texture(0)]],
                          texture2d<float, access::read> pCur [[texture(1)]],
                          texture2d<float, access::write> pNext [[texture(2)]],
                          texture2d<float, access::read> mat [[texture(3)]],
                          texture2d<float, access::read_write> energy [[texture(4)]],
                          constant SimParams &prm [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= uint(prm.width) || gid.y >= uint(prm.height)) return;
        float2 m = mat.read(gid).rg;
        if (m.x > 0.5) { pNext.write(float4(0.0), gid); return; }
        int2 size = int2(prm.width, prm.height);
        int2 q = int2(gid);
        float c = pCur.read(gid).r;
        float pm = pPrev.read(gid).r;
        float lap = neighbour(pCur, mat, q + int2(1, 0), size, c)
                  + neighbour(pCur, mat, q + int2(-1, 0), size, c)
                  + neighbour(pCur, mat, q + int2(0, 1), size, c)
                  + neighbour(pCur, mat, q + int2(0, -1), size, c) - 4.0 * c;
        float sd = 0.5 * m.y * prm.dt;
        float next = (2.0 * c - pm * (1.0 - sd) + prm.lambda2 * lap) / (1.0 + sd);
        if (prm.srcAmp != 0.0) {
            float2 p = float2(gid) + 0.5;
            float2 d0 = p - (prm.src0 + 0.5);
            float2 d1 = p - (prm.src1 + 0.5);
            float s2 = 2.0 * prm.srcRadius * prm.srcRadius;
            next += prm.srcAmp * (exp(-dot(d0, d0) / s2) + exp(-dot(d1, d1) / s2));
        }
        pNext.write(float4(next, 0.0, 0.0, 0.0), gid);
        float e = energy.read(gid).r;
        energy.write(float4(e * prm.energyDecay + next * next * (1.0 - prm.energyDecay), 0.0, 0.0, 0.0), gid);
    }

    struct VOut { float4 position [[position]]; float2 uv; };

    vertex VOut wave_vertex(uint vid [[vertex_id]]) {
        float2 p = float2((vid << 1) & 2, vid & 2);
        VOut o;
        o.position = float4(p * 2.0 - 1.0, 0.0, 1.0);
        o.uv = float2(p.x, 1.0 - p.y);
        return o;
    }

    float bilinear(texture2d<float, access::read> t, float2 g) {
        float2 f = g - 0.5;
        int2 i0 = int2(floor(f));
        float2 w = f - float2(i0);
        int2 hi = int2(t.get_width() - 1, t.get_height() - 1);
        int2 a = clamp(i0, int2(0), hi), b = clamp(i0 + int2(1, 0), int2(0), hi);
        int2 c = clamp(i0 + int2(0, 1), int2(0), hi), d = clamp(i0 + int2(1, 1), int2(0), hi);
        float top = mix(t.read(uint2(a)).r, t.read(uint2(b)).r, w.x);
        float bot = mix(t.read(uint2(c)).r, t.read(uint2(d)).r, w.x);
        return mix(top, bot, w.y);
    }

    float3 srgb2lin(float3 c) { return pow(c, float3(2.2)); }

    fragment float4 wave_fragment(VOut in [[stage_in]],
                                  texture2d<float, access::read> pCur [[texture(0)]],
                                  texture2d<float, access::read> energy [[texture(1)]],
                                  texture2d<float, access::read> mat [[texture(2)]],
                                  constant DisplayParams &d [[buffer(0)]]) {
        float2 g = d.cropOrigin + in.uv * d.cropSize;
        float3 bg = srgb2lin(float3(11.0, 14.0, 20.0) / 255.0);   // obsidian #0B0E14
        float3 col = bg;
        float2 mm = mat.read(uint2(clamp(g, float2(0.0), float2(float(mat.get_width() - 1), float(mat.get_height() - 1))))).rg;
        bool solid = mm.x > 0.5;

        if (!solid) {
            if (d.mode == 0) {
                float v = clamp(bilinear(pCur, g) * d.gain, -1.5, 1.5);
                float3 cyan = srgb2lin(float3(0.05, 0.85, 1.0));
                float3 blue = srgb2lin(float3(0.10, 0.25, 0.95));
                float3 amber = srgb2lin(float3(1.0, 0.70, 0.10));
                float3 crimson = srgb2lin(float3(1.0, 0.10, 0.20));
                if (v >= 0.0) {
                    col = mix(bg, amber, smoothstep(0.0, 0.55, v));
                    col = mix(col, crimson, smoothstep(0.55, 1.0, v));
                    col *= 1.0 + 0.9 * max(v - 0.8, 0.0);     // HDR highlight on strong compression
                } else {
                    float a = -v;
                    col = mix(bg, blue, smoothstep(0.0, 0.5, a));
                    col = mix(col, cyan, smoothstep(0.5, 1.0, a));
                    col *= 1.0 + 0.9 * max(a - 0.8, 0.0);
                }
            } else {
                float e = sqrt(max(bilinear(energy, g), 0.0)) * d.energyGain;
                e = clamp(e, 0.0, 1.0);
                e = e * e;                                  // energy scale: nodes read dark, antinodes hot
                float3 blue = srgb2lin(float3(0.10, 0.25, 0.95));
                float3 cyan = srgb2lin(float3(0.05, 0.85, 1.0));
                float3 amber = srgb2lin(float3(1.0, 0.70, 0.10));
                float3 crimson = srgb2lin(float3(1.0, 0.10, 0.20));
                col = mix(bg, blue, smoothstep(0.0, 0.25, e));
                col = mix(col, cyan, smoothstep(0.25, 0.5, e));
                col = mix(col, amber, smoothstep(0.5, 0.75, e));
                col = mix(col, crimson, smoothstep(0.75, 1.0, e));
                col *= 1.0 + 0.8 * max(e - 0.9, 0.0) * 10.0;
            }
            // Porous absorbers (panels, traps, curtains): teal tint proportional to damping.
            float tint = clamp(mm.y / 4000.0, 0.0, 1.0);
            if (mm.y > 500.0) col = mix(col, srgb2lin(float3(0.10, 0.65, 0.55)), 0.45 * tint + 0.2);
        } else {
            col = srgb2lin(float3(0.20, 0.24, 0.32));
        }

        // Subtle glowing 0.5 m grid.
        float2 room = (g - d.roomOrigin) * d.dx;
        float2 f = fract(room / 0.5);
        float2 dist = min(f, 1.0 - f) * 0.5;
        float pixelM = d.dx * d.cropSize.x / max(d.viewSize.x, 1.0);
        float line = 1.0 - smoothstep(0.0, 1.3 * pixelM, min(dist.x, dist.y));
        if (!solid) col += srgb2lin(float3(0.25, 0.45, 0.65)) * line * 0.10;

        // Crisp edge on solid boundaries.
        float2 eg = g;
        bool edge = false;
        for (int k = 0; k < 4; k++) {
            float2 o = k == 0 ? float2(1, 0) : (k == 1 ? float2(-1, 0) : (k == 2 ? float2(0, 1) : float2(0, -1)));
            float2 s = clamp(eg + o * 1.2, float2(0.0), float2(float(mat.get_width() - 1), float(mat.get_height() - 1)));
            if ((mat.read(uint2(s)).r > 0.5) != solid) edge = true;
        }
        if (edge) col = srgb2lin(float3(0.62, 0.72, 0.85));
        return float4(col, 1.0);
    }
    """
}

public enum WaveExcitation: Equatable {
    /// Periodic Ricker wavelets (centre ≈ 150 Hz) so wavefronts and reflections are visible.
    case pulses
    /// Continuous sine at a room-mode frequency to reveal standing-wave antinodes and nodes.
    case tone(Double)
}

public enum WaveDisplayMode: Int { case live = 0, steadyState = 1 }

/// GPU 2D FDTD solver for ∂²p/∂t² + σ ∂p/∂t = c² ∇²p with rigid walls and porous absorber layers.
public final class WaveSimulationController: NSObject, MTKViewDelegate {
    struct SimParams {
        var width: Int32 = 0
        var height: Int32 = 0
        var lambda2: Float = 0.45
        var energyDecay: Float = 0.9995
        var src0 = SIMD2<Float>(0, 0)
        var src1 = SIMD2<Float>(0, 0)
        var srcAmp: Float = 0
        var srcRadius: Float = 1.6
        var dt: Float = 0
        var pad: Float = 0
    }

    struct DisplayParams {
        var gain: Float = 1
        var energyGain: Float = 1
        var mode: Int32 = 0
        var dx: Float = 0.02
        var cropOrigin = SIMD2<Float>(0, 0)
        var cropSize = SIMD2<Float>(1, 1)
        var roomOrigin = SIMD2<Float>(0, 0)
        var viewSize = SIMD2<Float>(1, 1)
    }

    public let device: MTLDevice
    private let queue: MTLCommandQueue
    private var stepPipeline: MTLComputePipelineState!
    private var renderPipeline: MTLRenderPipelineState!
    private var pressure: [MTLTexture] = []
    private var energy: MTLTexture!
    private var material: MTLTexture!
    private var rotation = 0
    private var stepCount = 0
    private var frameCount = 0

    public private(set) var grid: SimGrid
    public var scene: SimScene { didSet { rebuildMaterials() } }
    public var excitation: WaveExcitation = .pulses { didSet { if excitation != oldValue { resetField() } } }
    public var displayMode: WaveDisplayMode = .live
    public var isPaused = false
    /// Simulation steps per rendered frame (more = faster simulated time).
    public var stepsPerFrame = 90
    /// Brightness multiplier on top of the automatic gain.
    public var brightness: Float = 1
    public private(set) var gridSize: Int
    private var autoGain: Float = 2
    private var holdP: Float = 0
    private var holdE: Float = 0
    private var autoEnergyGain: Float = 4
    private let lambda2: Float = 0.45

    /// Seconds of simulated time per second of wall-clock time at 60 fps.
    public var timeScale: Double { Double(stepsPerFrame) * 60 * dt }
    private var dt: Double { (Double(lambda2)).squareRoot() * grid.dx / Acoustics.speedOfSound }

    public init?(scene: SimScene, gridSize: Int = 256) {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = queue
        self.scene = scene
        self.gridSize = gridSize
        self.grid = SimGrid(scene: scene, size: gridSize)
        super.init()
        do { try buildPipelines() } catch { return nil }
        allocateTextures()
        rebuildMaterials()
    }

    private func buildPipelines() throws {
        let library = try device.makeLibrary(source: AcousticWaveSimulationSource.source, options: nil)
        stepPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "fdtd_step")!)
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = library.makeFunction(name: "wave_vertex")
        desc.fragmentFunction = library.makeFunction(name: "wave_fragment")
        desc.colorAttachments[0].pixelFormat = .rgba16Float
        renderPipeline = try device.makeRenderPipelineState(descriptor: desc)
    }

    private func makeTexture(_ format: MTLPixelFormat) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: gridSize, height: gridSize, mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = device.hasUnifiedMemory ? .shared : .managed
        return device.makeTexture(descriptor: d)!
    }

    private func allocateTextures() {
        pressure = (0..<3).map { _ in makeTexture(.r32Float) }
        energy = makeTexture(.r32Float)
        material = makeTexture(.rg32Float)
        resetField()
    }

    public func setGridSize(_ n: Int) {
        guard n != gridSize else { return }
        gridSize = n
        grid = SimGrid(scene: scene, size: n)
        allocateTextures()
        rebuildMaterials()
    }

    private func zero(_ t: MTLTexture, components: Int) {
        let zeros = [Float](repeating: 0, count: gridSize * gridSize * components)
        zeros.withUnsafeBytes {
            t.replace(region: MTLRegionMake2D(0, 0, gridSize, gridSize), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: gridSize * components * 4)
        }
    }

    public func resetField() {
        guard !pressure.isEmpty else { return }
        for t in pressure { zero(t, components: 1) }
        zero(energy, components: 1)
        stepCount = 0
        rotation = 0
        autoGain = 20
        autoEnergyGain = 20
        holdP = 0
        holdE = 0
    }

    private func rebuildMaterials() {
        grid = SimGrid(scene: scene, size: gridSize)
        var data = [Float](repeating: 0, count: gridSize * gridSize * 2)
        for i in 0..<(gridSize * gridSize) {
            data[2 * i] = grid.solid[i]
            data[2 * i + 1] = grid.sigma[i]
        }
        data.withUnsafeBytes {
            material.replace(region: MTLRegionMake2D(0, 0, gridSize, gridSize), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: gridSize * 8)
        }
    }

    // MARK: Geometry helpers for the SwiftUI overlay

    private var crop: (origin: SIMD2<Double>, size: SIMD2<Double>) {
        let pad = Double(SimGrid.wallCells + 1)
        return (SIMD2(Double(grid.originX) - pad, Double(grid.originY) - pad), SIMD2(Double(grid.cellsX) + 2 * pad, Double(grid.cellsY) + 2 * pad))
    }

    /// Aspect ratio (width/height) of the visible room area.
    public var aspectRatio: Double { crop.size.x / crop.size.y }

    /// Room metres → normalised view coordinates (0...1, origin top-left).
    public func normalizedPoint(forRoom p: SIMD2<Double>) -> SIMD2<Double> {
        let c = crop
        return SIMD2((Double(grid.originX) + p.x / grid.dx - c.origin.x) / c.size.x, (Double(grid.originY) + p.y / grid.dx - c.origin.y) / c.size.y)
    }

    public func roomPoint(forNormalized n: SIMD2<Double>) -> SIMD2<Double> {
        let c = crop
        return SIMD2(((n.x * c.size.x + c.origin.x) - Double(grid.originX)) * grid.dx, ((n.y * c.size.y + c.origin.y) - Double(grid.originY)) * grid.dx)
    }

    // MARK: Source signal

    private func sourceAmplitude(step: Int) -> Float {
        let t = Double(step) * dt
        switch excitation {
        case .tone(let f):
            let ramp = min(1, t / 0.03)
            return Float(0.02 * ramp * sin(2 * Double.pi * f * t))
        case .pulses:
            let period = 0.6
            let local = t.truncatingRemainder(dividingBy: period) - 0.01
            let f0 = 320.0
            let a = Double.pi * f0 * local
            // Derivative of a Ricker wavelet: the source enters the wave equation as a force, so a
            // zero-mean, zero-first-moment signal avoids a static pressure offset building up.
            return Float(0.6 * -2 * a * (3 - 2 * a * a) * exp(-a * a))
        }
    }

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

    /// Encodes `count` FDTD steps into the command buffer.
    func encodeSteps(_ count: Int, into cmd: MTLCommandBuffer) {
        guard let enc = cmd.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(stepPipeline)
        enc.setTexture(material, index: 3)
        enc.setTexture(energy, index: 4)
        let s0 = grid.cell(for: scene.speakers.first ?? SIMD2(0.5, 0.5))
        let s1 = grid.cell(for: scene.speakers.count > 1 ? scene.speakers[1] : (scene.speakers.first ?? SIMD2(0.5, 0.5)))
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let size = MTLSize(width: gridSize, height: gridSize, depth: 1)
        for _ in 0..<count {
            var p = SimParams()
            p.width = Int32(gridSize); p.height = Int32(gridSize)
            p.lambda2 = lambda2
            p.energyDecay = 0.9995
            p.src0 = SIMD2(Float(s0.x), Float(s0.y))
            p.src1 = SIMD2(Float(s1.x), Float(s1.y))
            p.srcAmp = sourceAmplitude(step: stepCount)
            p.dt = Float(dt)
            let prev = pressure[rotation % 3], cur = pressure[(rotation + 1) % 3], next = pressure[(rotation + 2) % 3]
            enc.setTexture(prev, index: 0)
            enc.setTexture(cur, index: 1)
            enc.setTexture(next, index: 2)
            enc.setBytes(&p, length: MemoryLayout<SimParams>.stride, index: 0)
            enc.dispatchThreads(size, threadsPerThreadgroup: tg)
            rotation = (rotation + 1) % 3
            stepCount += 1
        }
        enc.endEncoding()
    }

    /// Runs steps synchronously and reports the pressure range (used by tests and diagnostics).
    public func runForTesting(steps: Int) -> (maxAbs: Float, hasNaN: Bool) {
        guard let cmd = queue.makeCommandBuffer() else { return (0, false) }
        encodeSteps(steps, into: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()
        let n = gridSize
        var a = [Float](repeating: 0, count: n * n)
        let t = pressure[(rotation + 1) % 3]
        a.withUnsafeMutableBytes { t.getBytes($0.baseAddress!, bytesPerRow: n * 4, from: MTLRegionMake2D(0, 0, n, n), mipmapLevel: 0) }
        var m: Float = 0
        var nan = false
        for v in a { if v.isNaN { nan = true } else { m = max(m, abs(v)) } }
        return (m, nan)
    }

    public func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable, let pass = view.currentRenderPassDescriptor,
              let cmd = queue.makeCommandBuffer() else { return }

        if !isPaused { encodeSteps(stepsPerFrame, into: cmd) }

        let current = pressure[(rotation + 1) % 3]
        pass.colorAttachments[0].loadAction = .clear
        if let enc = cmd.makeRenderCommandEncoder(descriptor: pass) {
            enc.setRenderPipelineState(renderPipeline)
            let c = crop
            var d = DisplayParams()
            d.gain = autoGain * brightness
            d.energyGain = autoEnergyGain * brightness
            d.mode = Int32(displayMode.rawValue)
            d.dx = Float(grid.dx)
            d.cropOrigin = SIMD2(Float(c.origin.x), Float(c.origin.y))
            d.cropSize = SIMD2(Float(c.size.x), Float(c.size.y))
            d.roomOrigin = SIMD2(Float(grid.originX), Float(grid.originY))
            d.viewSize = SIMD2(Float(view.drawableSize.width), Float(view.drawableSize.height))
            enc.setFragmentTexture(current, index: 0)
            enc.setFragmentTexture(energy, index: 1)
            enc.setFragmentTexture(material, index: 2)
            enc.setFragmentBytes(&d, length: MemoryLayout<DisplayParams>.stride, index: 0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
        }
        cmd.present(drawable)
        frameCount += 1
        if device.hasUnifiedMemory && frameCount % 5 == 0 {
            let pressureTexture = current, energyTexture = energy!
            let exclude = scene.speakers.map { grid.cell(for: $0) }
            cmd.addCompletedHandler { [weak self] _ in self?.updateAutoGain(pressure: pressureTexture, energy: energyTexture, exclude: exclude) }
        }
        cmd.commit()
    }

    /// Reads the (unified-memory) textures after a frame to keep the colour scale sensible.
    private func updateAutoGain(pressure p: MTLTexture, energy e: MTLTexture, exclude: [SIMD2<Int>]) {
        let n = gridSize
        var a = [Float](repeating: 0, count: n * n)
        var b = [Float](repeating: 0, count: n * n)
        a.withUnsafeMutableBytes { p.getBytes($0.baseAddress!, bytesPerRow: n * 4, from: MTLRegionMake2D(0, 0, n, n), mipmapLevel: 0) }
        b.withUnsafeMutableBytes { e.getBytes($0.baseAddress!, bytesPerRow: n * 4, from: MTLRegionMake2D(0, 0, n, n), mipmapLevel: 0) }
        var maxP: Float = 1e-6, maxE: Float = 1e-6
        for y in 0..<n {
            for x in 0..<n {
                // Ignore the hot spot right at the speakers so the room's field sets the colour scale.
                if exclude.contains(where: { abs($0.x - x) < 9 && abs($0.y - y) < 9 }) { continue }
                maxP = max(maxP, abs(a[y * n + x]))
                maxE = max(maxE, b[y * n + x])
            }
        }
        // Peak-hold with slow release (~2 s half-life): the colour scale must not creep up between pulses,
        // otherwise every new wavefront would flash the whole room saturated.
        holdP = max(maxP, holdP * 0.97)
        holdE = max(maxE, holdE * 0.97)
        let targetP = min(max(0.9 / holdP, 1e-4), 400)
        let targetE = min(max(0.9 / holdE.squareRoot(), 1e-4), 600)
        if ProcessInfo.processInfo.environment["RESONANCE_DEBUG"] != nil { FileHandle.standardError.write(Data("maxP=\(maxP) maxE=\(maxE) tP=\(targetP) tE=\(targetE)\n".utf8)) }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.autoGain = targetP < self.autoGain ? targetP : min(targetP, self.autoGain * 1.6)
            self.autoEnergyGain = targetE < self.autoEnergyGain ? targetE : min(targetE, self.autoEnergyGain * 1.6)
        }
    }
}
