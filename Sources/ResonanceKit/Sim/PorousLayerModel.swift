import Foundation

/// Minimal complex arithmetic for the absorber model.
struct Complex {
    var re: Double, im: Double
    init(_ re: Double, _ im: Double = 0) { self.re = re; self.im = im }
    static func + (a: Complex, b: Complex) -> Complex { Complex(a.re + b.re, a.im + b.im) }
    static func - (a: Complex, b: Complex) -> Complex { Complex(a.re - b.re, a.im - b.im) }
    static func * (a: Complex, b: Complex) -> Complex { Complex(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re) }
    static func / (a: Complex, b: Complex) -> Complex {
        let d = b.re * b.re + b.im * b.im
        return Complex((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d)
    }
    var magnitudeSquared: Double { re * re + im * im }
    var squareRoot: Complex {
        let r = magnitudeSquared.squareRoot().squareRoot()
        let theta = atan2(im, re) / 2
        return Complex(r * cos(theta), r * sin(theta))
    }
}

/// Rigid-backed porous layer treated as an equivalent fluid with friction on the particle velocity
/// (ρ ∂v/∂t + R v = −∇p, σ = R/ρ). This is the same physics the 3D solver integrates inside absorbers, so
/// the absorption curves shown to the user are what the simulation actually does: thin layers do nothing in
/// the bass (velocity is ~0 at the wall) while thick ones become effective as they approach a quarter wavelength.
public enum PorousLayerModel {
    /// Normal-incidence absorption coefficient at `frequency`.
    public static func absorption(frequency f: Double, thickness d: Double, sigma: Double) -> Double {
        let w = 2 * Double.pi * f
        let s = Complex(1, -sigma / w).squareRoot                 // normalised characteristic impedance; k = (w/c) s
        let kRe = (w / Acoustics.speedOfSound) * s.re, kIm = (w / Acoustics.speedOfSound) * s.im
        let a = 2 * kIm * d, b = -2 * kRe * d                    // E = exp(-2 j k d)
        let e = Complex(exp(a) * cos(b), exp(a) * sin(b))
        let z = s * (Complex(1) + e) / (Complex(1) - e)
        let r = (z - Complex(1)) / (z + Complex(1))
        return min(1, max(0, 1 - r.magnitudeSquared))
    }

    /// Mean absorption over the 1/3-octave points between `from` and `to` Hz.
    public static func bandAlpha(thickness: Double, sigma: Double, from: Double, to: Double) -> Double {
        var f = from, sum = 0.0, n = 0.0
        while f <= to * 1.001 { sum += absorption(frequency: f, thickness: thickness, sigma: sigma); n += 1; f *= pow(2, 1.0 / 3) }
        return n > 0 ? sum / n : 0
    }
}

/// Real specific admittance β of a wall (flux u_n = β p / ρc) ↔ random-incidence (statistical) absorption.
public enum BoundaryAdmittance {
    /// Paris formula for a locally reacting surface with real admittance.
    public static func statisticalAlpha(beta: Double) -> Double {
        let n = 400
        var sum = 0.0
        for i in 0..<n {
            let theta = (Double(i) + 0.5) / Double(n) * Double.pi / 2
            let c = cos(theta)
            let r = (c - beta) / (c + beta)
            sum += (1 - r * r) * 2 * sin(theta) * c * (Double.pi / 2 / Double(n))
        }
        return min(1, max(0, sum))
    }

    /// β that gives the requested statistical absorption (bisection; α is increasing in β up to ≈ 1).
    public static func beta(forStatisticalAlpha target: Double) -> Double {
        let a = min(max(target, 0.001), 0.9)
        var lo = 0.0, hi = 1.0
        for _ in 0..<60 {
            let mid = (lo + hi) / 2
            if statisticalAlpha(beta: mid) < a { lo = mid } else { hi = mid }
        }
        return (lo + hi) / 2
    }
}
