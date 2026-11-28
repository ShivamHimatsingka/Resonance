import Foundation

/// Normalised biquad coefficients (a0 == 1), Audio EQ Cookbook (RBJ) forms.
public struct BiquadCoefficients: Equatable {
    public var b0: Double, b1: Double, b2: Double, a1: Double, a2: Double

    public init(b0: Double, b1: Double, b2: Double, a1: Double, a2: Double) {
        self.b0 = b0; self.b1 = b1; self.b2 = b2; self.a1 = a1; self.a2 = a2
    }

    public static let identity = BiquadCoefficients(b0: 1, b1: 0, b2: 0, a1: 0, a2: 0)

    public static func peaking(frequency: Double, q: Double, gainDB: Double, sampleRate: Double) -> BiquadCoefficients {
        let a = pow(10, gainDB / 40)
        let w0 = 2 * Double.pi * min(frequency, sampleRate * 0.49) / sampleRate
        let alpha = sin(w0) / (2 * max(q, 0.05))
        let cosw = cos(w0)
        let a0 = 1 + alpha / a
        return BiquadCoefficients(
            b0: (1 + alpha * a) / a0,
            b1: (-2 * cosw) / a0,
            b2: (1 - alpha * a) / a0,
            a1: (-2 * cosw) / a0,
            a2: (1 - alpha / a) / a0)
    }

    public static func lowpass(frequency: Double, q: Double = 0.7071, sampleRate: Double) -> BiquadCoefficients {
        let w0 = 2 * Double.pi * frequency / sampleRate
        let alpha = sin(w0) / (2 * q)
        let cosw = cos(w0)
        let a0 = 1 + alpha
        return BiquadCoefficients(
            b0: ((1 - cosw) / 2) / a0,
            b1: (1 - cosw) / a0,
            b2: ((1 - cosw) / 2) / a0,
            a1: (-2 * cosw) / a0,
            a2: (1 - alpha) / a0)
    }

    public static func highpass(frequency: Double, q: Double = 0.7071, sampleRate: Double) -> BiquadCoefficients {
        let w0 = 2 * Double.pi * frequency / sampleRate
        let alpha = sin(w0) / (2 * q)
        let cosw = cos(w0)
        let a0 = 1 + alpha
        return BiquadCoefficients(
            b0: ((1 + cosw) / 2) / a0,
            b1: (-(1 + cosw)) / a0,
            b2: ((1 + cosw) / 2) / a0,
            a1: (-2 * cosw) / a0,
            a2: (1 - alpha) / a0)
    }

    public static func highShelf(frequency: Double, gainDB: Double, slope: Double = 1, sampleRate: Double) -> BiquadCoefficients {
        let a = pow(10, gainDB / 40)
        let w0 = 2 * Double.pi * frequency / sampleRate
        let cosw = cos(w0), sinw = sin(w0)
        let alpha = sinw / 2 * ((a + 1 / a) * (1 / slope - 1) + 2).squareRoot()
        let t = 2 * a.squareRoot() * alpha
        let a0 = (a + 1) - (a - 1) * cosw + t
        return BiquadCoefficients(
            b0: (a * ((a + 1) + (a - 1) * cosw + t)) / a0,
            b1: (-2 * a * ((a - 1) + (a + 1) * cosw)) / a0,
            b2: (a * ((a + 1) + (a - 1) * cosw - t)) / a0,
            a1: (2 * ((a - 1) - (a + 1) * cosw)) / a0,
            a2: ((a + 1) - (a - 1) * cosw - t) / a0)
    }

    /// Exact |H(e^{jw})| in dB at `frequency`.
    public func magnitudeDB(at frequency: Double, sampleRate: Double) -> Double {
        let w = 2 * Double.pi * frequency / sampleRate
        let c1 = cos(w), s1 = sin(w), c2 = cos(2 * w), s2 = sin(2 * w)
        let nr = b0 + b1 * c1 + b2 * c2
        let ni = -(b1 * s1 + b2 * s2)
        let dr = 1 + a1 * c1 + a2 * c2
        let di = -(a1 * s1 + a2 * s2)
        let num = nr * nr + ni * ni
        let den = dr * dr + di * di
        return 10 * log10(max(num, 1e-300) / max(den, 1e-300))
    }
}

/// One parametric EQ band (peaking). Only cuts are produced by the solver.
public struct PEQFilter: Identifiable, Equatable {
    public var id = UUID()
    public var frequency: Double
    public var q: Double
    public var gainDB: Double
    public var enabled = true

    public init(frequency: Double, q: Double, gainDB: Double, enabled: Bool = true) {
        self.frequency = frequency; self.q = q; self.gainDB = gainDB; self.enabled = enabled
    }

    public func coefficients(sampleRate: Double) -> BiquadCoefficients {
        .peaking(frequency: frequency, q: q, gainDB: gainDB, sampleRate: sampleRate)
    }
}

/// Series of biquad sections (transposed direct form II) for offline filtering.
public struct BiquadCascade {
    public var sections: [BiquadCoefficients]

    public init(sections: [BiquadCoefficients]) { self.sections = sections }

    public init(filters: [PEQFilter], sampleRate: Double) {
        self.sections = filters.filter { $0.enabled }.map { $0.coefficients(sampleRate: sampleRate) }
    }

    public func process(_ input: [Double]) -> [Double] {
        var data = input
        for c in sections {
            var z1 = 0.0, z2 = 0.0
            for i in 0..<data.count {
                let x = data[i]
                let y = c.b0 * x + z1
                z1 = c.b1 * x - c.a1 * y + z2
                z2 = c.b2 * x - c.a2 * y
                data[i] = y
            }
        }
        return data
    }

    public func magnitudeDB(at frequency: Double, sampleRate: Double) -> Double {
        sections.reduce(0) { $0 + $1.magnitudeDB(at: frequency, sampleRate: sampleRate) }
    }
}
