import Foundation

public struct LinearityResult: Equatable {
    /// Largest deviation (dB) between the normalised responses at two levels, 60–500 Hz.
    public var maxDeviationDB: Double
    public var comparedPoints: Int
    /// True when the mic or system appears to be applying AGC/compression/limiting.
    public var flagged: Bool
}

/// One measured position: impulse response, raw spectrum on the log grid and per-band SNR.
public struct MeasurementRecord: Identifiable {
    public let id = UUID()
    public var label: String
    public var date = Date()
    public var ir: ImpulseResponse
    public var rawPower: [Double]
    public var bandSNR: [BandSNR]
    public var linearity: LinearityResult?
    public var source: String
    public var eqApplied: Bool

    public var response: FrequencyResponse { FrequencyResponse.fromPower(rawPower) }
}

public enum MeasurementProcessor {
    /// Deconvolves a recording of `sweep` into a measurement record.
    public static func process(recording: [Double], sweep: SweepSignal, label: String, source: String, eqApplied: Bool = false) -> MeasurementRecord {
        let fs = sweep.configuration.sampleRate
        let result = Deconvolver.deconvolve(recording: recording, sweep: sweep)
        let samples = result.impulseResponse()
        let ir = ImpulseResponse(samples: samples, sampleRate: fs)
        return MeasurementRecord(label: label, ir: ir, rawPower: ResponseAnalyzer.power(of: ir),
                                 bandSNR: BandSNRAnalyzer.analyze(ir: ir), linearity: nil, source: source, eqApplied: eqApplied)
    }

    /// Builds a record from an impulse response captured directly (clap mode, imported IR).
    public static func record(from ir: ImpulseResponse, label: String, source: String) -> MeasurementRecord {
        MeasurementRecord(label: label, ir: ir, rawPower: ResponseAnalyzer.power(of: ir),
                          bandSNR: BandSNRAnalyzer.analyze(ir: ir), linearity: nil, source: source, eqApplied: false)
    }

    /// Compares two measurements taken at output levels ~12 dB apart. In a linear, time-invariant
    /// chain the normalised responses agree; AGC/limiters/noise suppression make them differ.
    public static func linearity(high: MeasurementRecord, low: MeasurementRecord) -> LinearityResult {
        let a = high.response.smoothed(fraction: 6).db
        let b = low.response.smoothed(fraction: 6).db
        let lo = FrequencyGrid.index(nearest: 60), hi = FrequencyGrid.index(nearest: 500)
        var maxDev = 0.0
        var points = 0
        for i in lo...hi {
            let f = FrequencyGrid.frequencies[i]
            let s1 = BandSNRAnalyzer.snr(at: f, in: high.bandSNR) ?? 0
            let s2 = BandSNRAnalyzer.snr(at: f, in: low.bandSNR) ?? 0
            guard s1 >= 15, s2 >= 15 else { continue }
            maxDev = max(maxDev, abs(a[i] - b[i]))
            points += 1
        }
        return LinearityResult(maxDeviationDB: maxDev, comparedPoints: points, flagged: points > 10 && maxDev > 1.0)
    }
}
