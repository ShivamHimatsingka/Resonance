import Foundation
import Accelerate

public enum Acoustics {
    /// Speed of sound in air at ~20 °C (m/s).
    public static let speedOfSound = 343.0
}

/// Power-of-two complex FFT backed by Accelerate (`vDSP_fft_zipD`), double precision.
public final class FFT {
    public let size: Int
    private let log2n: vDSP_Length
    private let setup: FFTSetupD

    public init(size: Int) {
        precondition(size >= 2 && (size & (size - 1)) == 0, "FFT size must be a power of two")
        self.size = size
        self.log2n = vDSP_Length(size.trailingZeroBitCount)
        guard let s = vDSP_create_fftsetupD(log2n, FFTRadix(kFFTRadix2)) else {
            preconditionFailure("Unable to create FFT setup for size \(size)")
        }
        self.setup = s
    }

    deinit { vDSP_destroy_fftsetupD(setup) }

    private static var cache: [Int: FFT] = [:]
    private static let cacheLock = NSLock()

    /// Shared, cached FFT plan for a given size.
    public static func shared(size: Int) -> FFT {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if let f = cache[size] { return f }
        let f = FFT(size: size)
        cache[size] = f
        return f
    }

    /// In-place complex transform. The inverse is scaled by 1/N so forward→inverse is the identity.
    public func transform(real: inout [Double], imag: inout [Double], inverse: Bool = false) {
        precondition(real.count == size && imag.count == size, "FFT buffers must match plan size")
        let n = vDSP_Length(size)
        let direction = inverse ? FFTDirection(kFFTDirection_Inverse) : FFTDirection(kFFTDirection_Forward)
        real.withUnsafeMutableBufferPointer { rp in
            imag.withUnsafeMutableBufferPointer { ip in
                var split = DSPDoubleSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                vDSP_fft_zipD(setup, &split, 1, log2n, direction)
                if inverse {
                    var scale = 1.0 / Double(size)
                    vDSP_vsmulD(rp.baseAddress!, 1, &scale, rp.baseAddress!, 1, n)
                    vDSP_vsmulD(ip.baseAddress!, 1, &scale, ip.baseAddress!, 1, n)
                }
            }
        }
    }

    /// Forward transform of a real signal, zero-padded to the plan size.
    public func forward(_ x: [Double]) -> (real: [Double], imag: [Double]) {
        var re = [Double](repeating: 0, count: size)
        let count = min(x.count, size)
        for i in 0..<count { re[i] = x[i] }
        var im = [Double](repeating: 0, count: size)
        transform(real: &re, imag: &im)
        return (re, im)
    }
}

public enum DSPMath {
    public static func nextPowerOfTwo(_ n: Int) -> Int {
        var p = 1
        while p < n { p <<= 1 }
        return max(p, 2)
    }

    /// Full linear convolution via zero-padded FFT; output length is a.count + b.count - 1.
    public static func convolve(_ a: [Double], _ b: [Double]) -> [Double] {
        guard !a.isEmpty, !b.isEmpty else { return [] }
        let outLen = a.count + b.count - 1
        let n = nextPowerOfTwo(outLen)
        let fft = FFT.shared(size: n)
        var (ar, ai) = fft.forward(a)
        let (br, bi) = fft.forward(b)
        for k in 0..<n {
            let r = ar[k] * br[k] - ai[k] * bi[k]
            let i = ar[k] * bi[k] + ai[k] * br[k]
            ar[k] = r
            ai[k] = i
        }
        fft.transform(real: &ar, imag: &ai, inverse: true)
        return Array(ar[0..<outLen])
    }

    public static func rms(_ x: ArraySlice<Double>) -> Double {
        guard !x.isEmpty else { return 0 }
        var sum = 0.0
        for v in x { sum += v * v }
        return (sum / Double(x.count)).squareRoot()
    }

    public static func rms(_ x: [Double]) -> Double { rms(x[...]) }
}

/// Small numeric helpers shared by the analysis code.
public enum Num {
    public static func db(power: Double) -> Double { 10 * log10(max(power, 1e-300)) }
    public static func db(amplitude: Double) -> Double { 20 * log10(max(abs(amplitude), 1e-150)) }
    public static func fromDB(_ db: Double) -> Double { pow(10, db / 20) }

    /// Centered moving average with edge clamping, computed with a running sum (O(n)).
    public static func movingAverage(_ x: [Double], halfWidth: Int) -> [Double] {
        let n = x.count
        guard n > 0, halfWidth > 0 else { return x }
        var cumulative = [Double](repeating: 0, count: n + 1)
        for i in 0..<n { cumulative[i + 1] = cumulative[i] + x[i] }
        var out = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let lo = max(0, i - halfWidth)
            let hi = min(n - 1, i + halfWidth)
            out[i] = (cumulative[hi + 1] - cumulative[lo]) / Double(hi - lo + 1)
        }
        return out
    }

    public static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid])
    }

    /// Centered rolling median with edge clamping.
    public static func rollingMedian(_ x: [Double], halfWidth: Int) -> [Double] {
        let n = x.count
        guard n > 0, halfWidth > 0 else { return x }
        var out = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let lo = max(0, i - halfWidth)
            let hi = min(n - 1, i + halfWidth)
            out[i] = median(Array(x[lo...hi]))
        }
        return out
    }

    /// Least-squares line fit y = slope * x + intercept.
    public static func linearRegression(x: [Double], y: [Double]) -> (slope: Double, intercept: Double)? {
        let n = min(x.count, y.count)
        guard n >= 2 else { return nil }
        var sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0
        for i in 0..<n {
            sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]
        }
        let dn = Double(n)
        let denom = dn * sxx - sx * sx
        guard abs(denom) > 1e-300 else { return nil }
        let slope = (dn * sxy - sx * sy) / denom
        return (slope, (sy - slope * sx) / dn)
    }
}
