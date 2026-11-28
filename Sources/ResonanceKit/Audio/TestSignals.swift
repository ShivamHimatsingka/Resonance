import Foundation

/// Pink noise (Paul Kellet's refined filter). Allocation-free, safe to call from the audio thread.
final class PinkNoiseGenerator {
    private var b0: Float = 0, b1: Float = 0, b2: Float = 0, b3: Float = 0, b4: Float = 0, b5: Float = 0, b6: Float = 0
    private var rng = SplitMix64(seed: 99)

    func render(_ out: UnsafeMutablePointer<Float>, frames: Int, gain: Float) {
        for i in 0..<frames {
            let w = Float(rng.uniform() * 2 - 1)
            b0 = 0.99886 * b0 + w * 0.0555179
            b1 = 0.99332 * b1 + w * 0.0750759
            b2 = 0.96900 * b2 + w * 0.1538520
            b3 = 0.86650 * b3 + w * 0.3104856
            b4 = 0.55000 * b4 + w * 0.5329522
            b5 = -0.7616 * b5 - w * 0.0168980
            let pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362
            b6 = w * 0.115926
            out[i] = pink * 0.11 * gain
        }
    }
}

/// Procedural "plucked strings + bass + drums" loop. It deliberately contains sustained low bass notes
/// (49–98 Hz) so room resonances are easy to hear when toggling the correction.
final class MusicLoop {
    private let fs: Double
    private let stepLength: Int
    private var sampleInStep = 0
    private var step = 0
    private var bassPhase = 0.0, bassFreq = 55.0, bassEnv = 0.0
    private var kickPhase = 0.0, kickTime = 10.0
    private var hatEnv: Float = 0
    private var rng = SplitMix64(seed: 5)

    private struct Pluck {
        var buffer = [Float](repeating: 0, count: 2048)
        var length = 0, index = 0
        var gain: Float = 0
    }
    private var plucks = [Pluck(), Pluck(), Pluck()]
    private var nextPluck = 0

    private let bassPattern: [Double] = [55, 0, 55, 82.4, 0, 73.4, 65.4, 0, 49, 0, 49, 73.4, 0, 65.4, 55, 0]
    private let arpeggio: [Double] = [220, 261.6, 329.6, 392, 329.6, 261.6, 220, 196]

    init(sampleRate: Double) {
        fs = sampleRate
        stepLength = Int(sampleRate * 60 / 96 / 2) // 8th notes at 96 BPM
    }

    private func trigger(step: Int) {
        let bass = bassPattern[step % bassPattern.count]
        if bass > 0 { bassFreq = bass; bassEnv = 1 }
        if step % 4 == 0 { kickTime = 0 }
        if step % 2 == 1 { hatEnv = 1 }
        if step % 2 == 0 {
            let f = arpeggio[(step / 2) % arpeggio.count]
            let length = min(2047, Int(fs / f))
            var p = Pluck()
            p.length = length
            p.gain = 1
            for i in 0..<length { p.buffer[i] = Float(rng.uniform() * 2 - 1) * 0.5 }
            plucks[nextPluck] = p
            nextPluck = (nextPluck + 1) % plucks.count
        }
    }

    func render(_ out: UnsafeMutablePointer<Float>, frames: Int, gain: Float) {
        for i in 0..<frames {
            if sampleInStep == 0 { trigger(step: step) }
            // Bass: fundamental + 2nd/3rd harmonics, exponential decay.
            let bass = Float(bassEnv) * Float(sin(bassPhase) + 0.3 * sin(2 * bassPhase) + 0.12 * sin(3 * bassPhase)) * 0.35
            bassPhase += 2 * Double.pi * bassFreq / fs
            if bassPhase > 2 * Double.pi * 1000 { bassPhase -= 2 * Double.pi * 1000 }
            bassEnv *= 0.99994
            // Kick: sine with falling pitch.
            var kick: Float = 0
            if kickTime < 0.35 {
                let freq = 45 + 90 * exp(-kickTime * 28)
                kickPhase += 2 * Double.pi * freq / fs
                kick = Float(sin(kickPhase) * exp(-kickTime * 9)) * 0.5
                kickTime += 1 / fs
            }
            // Hat: short noise burst.
            let hat = Float(rng.uniform() * 2 - 1) * hatEnv * 0.06
            hatEnv *= 0.9985
            // Karplus-Strong plucks.
            var pluckSum: Float = 0
            for p in 0..<plucks.count where plucks[p].gain > 0.001 && plucks[p].length > 1 {
                let len = plucks[p].length
                let idx = plucks[p].index
                let next = (idx + 1) % len
                let y = plucks[p].buffer[idx]
                plucks[p].buffer[idx] = 0.4985 * (y + plucks[p].buffer[next])
                plucks[p].index = next
                plucks[p].gain *= 0.99998
                pluckSum += y * 0.35
            }
            out[i] = (bass + kick + hat + pluckSum) * gain
            sampleInStep += 1
            if sampleInStep >= stepLength {
                sampleInStep = 0
                step = (step + 1) % 16
            }
        }
    }
}
