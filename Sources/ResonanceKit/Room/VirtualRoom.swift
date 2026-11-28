import Foundation

/// Shoebox room for Demo mode. The impulse response is generated with the image-source method
/// (Allen & Berkley), which for a rectangular room with real reflection coefficients reproduces the
/// room's modal behaviour at low frequencies as well as its early reflections and reverberant tail.
public struct VirtualRoom: Equatable {
    public var name: String
    public var dimensions: RoomDimensions
    /// Absorption coefficients (0...1) per surface.
    public var frontBackWallAbsorption: Double
    public var sideWallAbsorption: Double
    public var floorAbsorption: Double
    public var ceilingAbsorption: Double
    public var source: SIMD3<Double>
    public var listener: SIMD3<Double>

    public init(name: String, dimensions: RoomDimensions, frontBackWallAbsorption: Double, sideWallAbsorption: Double,
                floorAbsorption: Double, ceilingAbsorption: Double, source: SIMD3<Double>, listener: SIMD3<Double>) {
        self.name = name; self.dimensions = dimensions
        self.frontBackWallAbsorption = frontBackWallAbsorption; self.sideWallAbsorption = sideWallAbsorption
        self.floorAbsorption = floorAbsorption; self.ceilingAbsorption = ceilingAbsorption
        self.source = source; self.listener = listener
    }

    public static let smallBedroom = VirtualRoom(
        name: "Small Untreated Bedroom",
        dimensions: RoomDimensions(length: 3.9, width: 3.2, height: 2.5),
        frontBackWallAbsorption: 0.09, sideWallAbsorption: 0.10, floorAbsorption: 0.20, ceilingAbsorption: 0.06,
        source: SIMD3(0.45, 0.9, 1.1), listener: SIMD3(2.5, 1.6, 1.2))

    public static let concreteBox = VirtualRoom(
        name: "Square Concrete Box",
        dimensions: RoomDimensions(length: 4.0, width: 4.0, height: 2.8),
        frontBackWallAbsorption: 0.03, sideWallAbsorption: 0.03, floorAbsorption: 0.04, ceilingAbsorption: 0.03,
        source: SIMD3(0.6, 1.5, 1.2), listener: SIMD3(2.6, 2.0, 1.2))

    public static let treatedStudio = VirtualRoom(
        name: "Treated Studio",
        dimensions: RoomDimensions(length: 5.6, width: 4.2, height: 2.9),
        frontBackWallAbsorption: 0.42, sideWallAbsorption: 0.35, floorAbsorption: 0.25, ceilingAbsorption: 0.45,
        source: SIMD3(0.9, 1.4, 1.2), listener: SIMD3(3.4, 2.1, 1.2))

    public static let presets: [VirtualRoom] = [.smallBedroom, .concreteBox, .treatedStudio]

    /// Sabine reverberation time (s), for reference and tests.
    public var sabineRT60: Double {
        let d = dimensions
        let a = 2 * d.width * d.height * frontBackWallAbsorption + 2 * d.length * d.height * sideWallAbsorption
            + d.length * d.width * (floorAbsorption + ceilingAbsorption)
        return 0.161 * d.volume / a
    }

    /// Image-source impulse response with fractional (2-tap) delays.
    public func impulseResponse(sampleRate fs: Double, seconds: Double, deviceColoration: Bool = true) -> [Double] {
        let c = Acoustics.speedOfSound
        let maxDist = seconds * c
        let length = Int(seconds * fs)
        var h = [Double](repeating: 0, count: length + 2)

        struct Image { var d: Double; var a: Double }
        func axisImages(L: Double, s: Double, r: Double, a0: Double, a1: Double) -> [Image] {
            let b0 = (1 - a0).squareRoot(), b1 = (1 - a1).squareRoot()
            let nMax = Int(maxDist / (2 * L)) + 1
            var out: [Image] = []
            for n in -nMax...nMax {
                for q in 0...1 {
                    let pos = 2 * Double(n) * L + (q == 0 ? s : -s)
                    let d = pos - r
                    if abs(d) > maxDist { continue }
                    out.append(Image(d: d, a: pow(b0, Double(abs(n - q))) * pow(b1, Double(abs(n)))))
                }
            }
            return out.sorted { abs($0.d) < abs($1.d) }
        }
        let dm = dimensions
        let xs = axisImages(L: dm.length, s: source.x, r: listener.x, a0: frontBackWallAbsorption, a1: frontBackWallAbsorption)
        let ys = axisImages(L: dm.width, s: source.y, r: listener.y, a0: sideWallAbsorption, a1: sideWallAbsorption)
        let zs = axisImages(L: dm.height, s: source.z, r: listener.z, a0: floorAbsorption, a1: ceilingAbsorption)
        let max2 = maxDist * maxDist
        for ix in xs {
            let dx2 = ix.d * ix.d
            if dx2 > max2 { break }
            for iy in ys {
                let dxy2 = dx2 + iy.d * iy.d
                if dxy2 > max2 { break }
                let axy = ix.a * iy.a
                for iz in zs {
                    let dist2 = dxy2 + iz.d * iz.d
                    if dist2 > max2 { break }
                    let dist = max(dist2.squareRoot(), 0.05)
                    let pos = dist / c * fs
                    let i0 = Int(pos)
                    let frac = pos - Double(i0)
                    let amp = axy * iz.a / (4 * Double.pi * dist)
                    h[i0] += amp * (1 - frac)
                    h[i0 + 1] += amp * frac
                }
            }
        }
        h.removeLast(2)
        guard deviceColoration else { return h }
        // Emulate an imperfect speaker/mic chain: 45 Hz high-pass and a gentle HF shelf. The analysis
        // must see through this smooth coloration (that is the point of the baseline method).
        let chain = BiquadCascade(sections: [
            .highpass(frequency: 45, q: 0.7, sampleRate: fs),
            .highShelf(frequency: 5000, gainDB: -3, sampleRate: fs)
        ])
        return chain.process(h)
    }

    /// Simulates playing `playback` through the room and recording it with a mic: latency, RIR, noise.
    public func recording(playback: [Double], sampleRate fs: Double, noiseDBFS: Double = -75, latencySamples: Int = 1850,
                          rirSeconds: Double? = nil, seed: UInt64 = 7) -> [Double] {
        let seconds = rirSeconds ?? min(1.3, max(0.5, sabineRT60 * 1.4 + 0.1))
        let rir = impulseResponse(sampleRate: fs, seconds: seconds)
        let wet = DSPMath.convolve(playback, rir)
        var out = [Double](repeating: 0, count: playback.count + Int(seconds * fs) + latencySamples)
        // Scale so the direct sound peaks around -20 dBFS regardless of room geometry.
        var peak = 1e-12
        for v in wet { peak = max(peak, abs(v)) }
        let norm = 0.1 / peak
        for i in 0..<wet.count where i + latencySamples < out.count { out[i + latencySamples] = wet[i] * norm }
        var rng = SplitMix64(seed: seed)
        let noiseAmp = pow(10, noiseDBFS / 20)
        for i in 0..<out.count { out[i] += noiseAmp * rng.gaussian() }
        return out
    }
}

/// Small deterministic RNG so demo measurements and tests are reproducible.
public struct SplitMix64 {
    private var state: UInt64
    public init(seed: UInt64) { state = seed &+ 0x9E3779B97F4A7C15 }
    public mutating func next() -> UInt64 {
        state = state &+ 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    public mutating func uniform() -> Double { Double(next() >> 11) / Double(1 << 53) }
    public mutating func gaussian() -> Double {
        let u1 = max(uniform(), 1e-12), u2 = uniform()
        return (-2 * log(u1)).squareRoot() * cos(2 * Double.pi * u2)
    }
}
