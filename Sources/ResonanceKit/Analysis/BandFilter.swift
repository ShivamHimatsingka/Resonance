import Foundation

/// Zero-phase band filtering of a fixed segment by spectral masking. The forward FFT is computed
/// once and reused for any number of bands.
public struct BandSpectrum {
    private let length: Int
    private let size: Int
    private let sampleRate: Double
    private let real: [Double]
    private let imag: [Double]

    public init(samples: [Double], sampleRate: Double) {
        self.length = samples.count
        self.sampleRate = sampleRate
        self.size = DSPMath.nextPowerOfTwo(max(2, samples.count))
        let (re, im) = FFT.shared(size: size).forward(samples)
        self.real = re
        self.imag = im
    }

    /// Band-limited copy of the segment, with raised-cosine skirts of `skirtOctaves` on both edges.
    public func filtered(low: Double, high: Double, skirtOctaves: Double = 1.0 / 12.0) -> [Double] {
        var re = real
        var im = imag
        let binHz = sampleRate / Double(size)
        let half = size / 2
        for k in 0...half {
            let f = Double(k) * binHz
            let g = BandSpectrum.gain(f: f, low: low, high: high, skirt: skirtOctaves)
            re[k] *= g
            im[k] *= g
            if k > 0 && k < half {
                re[size - k] *= g
                im[size - k] *= g
            }
        }
        FFT.shared(size: size).transform(real: &re, imag: &im, inverse: true)
        return Array(re[0..<length])
    }

    private static func gain(f: Double, low: Double, high: Double, skirt: Double) -> Double {
        if f <= 0 { return 0 }
        let loStart = low * pow(2, -skirt)
        let hiEnd = high * pow(2, skirt)
        if f < loStart || f > hiEnd { return 0 }
        if f >= low && f <= high { return 1 }
        if f < low {
            let t = log2(f / loStart) / skirt
            return 0.5 * (1 - cos(Double.pi * t))
        }
        let t = log2(f / high) / skirt
        return 0.5 * (1 + cos(Double.pi * t))
    }
}

public struct BandSNR: Equatable {
    public var centerFrequency: Double
    public var snrDB: Double
}

public enum Bands {
    public static let thirdOctaveCenters: [Double] = [
        31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
        1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000
    ]
    public static let octaveCenters: [Double] = [125, 250, 500, 1000, 2000, 4000]

    public static func thirdOctaveEdges(_ c: Double) -> (Double, Double) { (c / pow(2, 1.0 / 6), c * pow(2, 1.0 / 6)) }
    public static func octaveEdges(_ c: Double) -> (Double, Double) { (c / 2.0.squareRoot(), c * 2.0.squareRoot()) }
}

public enum BandSNRAnalyzer {
    /// Per-1/3-octave peak-to-noise ratio. Peak = loudest short block after the direct sound; noise =
    /// mean power of the final part of the impulse response (where only noise remains).
    public static func analyze(ir: ImpulseResponse) -> [BandSNR] {
        let fs = ir.sampleRate
        let start = max(0, ir.directIndex - Int(0.005 * fs))
        guard ir.samples.count - start > Int(0.4 * fs) else { return [] }
        let seg = Array(ir.samples[start...])
        let spec = BandSpectrum(samples: seg, sampleRate: fs)
        let noiseLen = min(Int(1.5 * fs), max(Int(0.3 * fs), seg.count / 4))
        let noiseStart = seg.count - noiseLen
        var result: [BandSNR] = []
        for c in Bands.thirdOctaveCenters {
            let (lo, hi) = Bands.thirdOctaveEdges(c)
            let x = spec.filtered(low: lo, high: hi)
            let block = max(Int(0.005 * fs), Int(1.5 / c * fs))
            var peak = 1e-30
            let searchEnd = min(noiseStart - block, Int(0.25 * fs) + block)
            if searchEnd > 0 {
                var i = 0
                while i + block <= searchEnd {
                    var s = 0.0
                    for j in i..<(i + block) { s += x[j] * x[j] }
                    peak = max(peak, s / Double(block))
                    i += max(1, block / 2)
                }
            }
            var noise = 0.0
            for j in noiseStart..<seg.count { noise += x[j] * x[j] }
            noise = max(noise / Double(noiseLen), 1e-30)
            result.append(BandSNR(centerFrequency: c, snrDB: Num.db(power: peak / noise)))
        }
        return result
    }

    /// SNR at an arbitrary frequency (nearest 1/3-octave band); nil if unknown.
    public static func snr(at frequency: Double, in bands: [BandSNR]) -> Double? {
        guard !bands.isEmpty else { return nil }
        return bands.min { abs(log2($0.centerFrequency / frequency)) < abs(log2($1.centerFrequency / frequency)) }?.snrDB
    }
}
