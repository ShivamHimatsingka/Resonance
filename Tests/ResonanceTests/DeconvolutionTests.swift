import XCTest
@testable import ResonanceKit

final class DeconvolutionTests: XCTestCase {
    func testDelayedImpulseRecovery() {
        let fs = 48000.0
        let sweep = SweepGenerator.make(SweepConfiguration(duration: 1.5, sampleRate: fs))
        var delta = [Double](repeating: 0, count: 481)
        delta[480] = 1
        let recording = DSPMath.convolve(sweep.samples, delta)
        let result = Deconvolver.deconvolve(recording: recording, sweep: sweep)
        let ir = result.impulseResponse()
        var peakIndex = 0
        for i in 0..<ir.count where abs(ir[i]) > abs(ir[peakIndex]) { peakIndex = i }
        XCTAssertEqual(peakIndex, 480, accuracy: 2)
        XCTAssertEqual(abs(ir[peakIndex]), 1.0, accuracy: 0.05, "unit delta must recover unit peak")
        var noise = 0.0, n = 0
        for i in 0..<ir.count where abs(i - peakIndex) > 200 { noise += ir[i] * ir[i]; n += 1 }
        let snr = 20 * log10(abs(ir[peakIndex]) / (noise / Double(n)).squareRoot())
        XCTAssertGreaterThan(snr, 40, "SNR \(snr) dB")
    }

    func testRecoveryWithAdditiveNoise() {
        let fs = 48000.0
        let sweep = SweepGenerator.make(SweepConfiguration(duration: 3, sampleRate: fs))
        var delta = [Double](repeating: 0, count: 961)
        delta[960] = 0.5
        var rec = DSPMath.convolve(sweep.samples, delta)
        var rng = SplitMix64(seed: 3)
        for i in 0..<rec.count { rec[i] += 0.02 * rng.gaussian() } // roughly 20 dB below the sweep
        let ir = Deconvolver.deconvolve(recording: rec, sweep: sweep).impulseResponse()
        var p = 0
        for i in 0..<ir.count where abs(ir[i]) > abs(ir[p]) { p = i }
        XCTAssertEqual(p, 960, accuracy: 2)
        XCTAssertEqual(ir[p], 0.5, accuracy: 0.05)
    }

    func testDistortionLandsBeforeTimeZero() {
        let fs = 48000.0
        let sweep = SweepGenerator.make(SweepConfiguration(duration: 3, sampleRate: fs))
        let distorted = sweep.samples.map { $0 + 0.2 * $0 * $0 / 0.25 } // strong 2nd-order distortion
        var rec = [Double](repeating: 0, count: 2400) + distorted
        rec += [Double](repeating: 0, count: 48000)
        let result = Deconvolver.deconvolve(recording: rec, sweep: sweep)
        let ir = result.impulseResponse()
        var p = 0
        for i in 0..<ir.count where abs(ir[i]) > abs(ir[p]) { p = i }
        XCTAssertEqual(p, 2400, accuracy: 2)
        let pre = result.preRoll(length: Int(0.6 * fs))
        let preEnergy = pre.reduce(0) { $0 + $1 * $1 }
        var postEnergy = 0.0
        for i in (p + 200)..<min(ir.count, p + Int(0.6 * fs)) { postEnergy += ir[i] * ir[i] }
        XCTAssertGreaterThan(preEnergy, 20 * postEnergy, "distortion products should precede the linear response")
    }

    func testSweepSpectrumIsFlatAfterDeconvolution() {
        let fs = 48000.0
        let sweep = SweepGenerator.make(SweepConfiguration(duration: 3, sampleRate: fs))
        var delta = [Double](repeating: 0, count: 100); delta[99] = 1
        let ir = ImpulseResponse(samples: Deconvolver.deconvolve(recording: DSPMath.convolve(sweep.samples, delta) + [Double](repeating: 0, count: 48000), sweep: sweep).impulseResponse(), sampleRate: fs)
        let r = FrequencyResponse.fromPower(ResponseAnalyzer.power(of: ir, windowSeconds: 0.05)).smoothed(fraction: 3)
        for f in [60.0, 100, 500, 2000, 8000] {
            XCTAssertEqual(r.value(at: f), 0, accuracy: 1.0, "response at \(f) Hz")
        }
    }
}

final class BiquadTests: XCTestCase {
    func testPeakingMagnitudeMatchesTimeDomainFilter() {
        let fs = 48000.0
        let c = BiquadCoefficients.peaking(frequency: 120, q: 6, gainDB: -9, sampleRate: fs)
        XCTAssertEqual(c.magnitudeDB(at: 120, sampleRate: fs), -9, accuracy: 0.01)
        XCTAssertEqual(c.magnitudeDB(at: 4000, sampleRate: fs), 0, accuracy: 0.05)
        for f in [100.0, 120, 140, 500] {
            let n = 48000
            let x = (0..<n).map { sin(2 * Double.pi * f * Double($0) / fs) }
            let y = BiquadCascade(sections: [c]).process(x)
            let tail = y[(n / 2)...].map { abs($0) }.max()!
            XCTAssertEqual(20 * log10(tail), c.magnitudeDB(at: f, sampleRate: fs), accuracy: 0.05)
        }
    }
}
