# Resonance

A native macOS (SwiftUI + Metal + Accelerate) room-acoustics tool that needs **no calibrated microphone**.
It measures your room with the Mac's **built-in mic** while a sweep plays through your **external speakers**,
finds bass-mode problems, reverberation and reflections, generates a **cut-only parametric EQ**, lets you
A/B it live, simulates treatments on a GPU wave model, and **proves the result by re-measuring**.

Zero dependencies · fully offline · ~4 MB app · macOS 14+ · Swift 5.10+

![Visualizer: materials palette, live wave simulation with treatments, predicted reverb and Hear this room](docs/visualizer.jpg)
*Visualizer: the room in real-time 3-D (orbit, zoom, drag speakers, click walls to place materials). A 60 Hz tone is painted onto the floor and walls as a sound-level map; blue bands are nulls. Below: simulated bass response at the listener vs the measurement. Left: materials with their real absorption curves.*

![Rendered 3-D room: speakers on stands, listener, sofa, desk, panels, curtain, window, ceiling cloud and the standing wave painted on the surfaces](docs/scene3d.png)

![Results: room health, trust report and detected room modes](docs/results.jpg)
*Results: health score, acoustic metrics, a trust report on the measurement, and detected modes matched to the room's theoretical modes (virtual bedroom shown).*

## Why it works without a calibrated mic
A mic/speaker response is smooth and broad; room modes are narrow. Resonance therefore:
- measures peaks as deviation above a robust 1-octave **rolling-median baseline** (slow coloration cancels),
- only ever **cuts** narrow peaks (max −12 dB, Q 2–12, 40–500 Hz) and never applies a tilt/shelf,
- gates everything by per-band **SNR** and a **linearity self-test** (two sweeps 12 dB apart expose AGC/limiting),
- averages up to 5 positions, and
- **verifies** with a before/after re-measurement (same mic, same position, so the mic response cancels exactly).

## The room visualizer is a real 3-D acoustic simulation, rendered in 3-D
A GPU finite-difference solver (staggered pressure/velocity scheme, Metal) runs your actual room: length × width × height, walls
absorbing like your measured RT60, speakers and listener at their real positions and heights, and every material placed at its real
height (panels at ear level, bass traps floor to ceiling, ceiling clouds, sofas, desks, windows).

- **Absorbers are physical**: porous layers are modelled as equivalent fluids with friction on the air velocity, so thin panels do almost
  nothing in the bass (velocity is ~0 at the wall) while 20 cm and deep corner traps work. The palette shows each material's real absorption
  curve (125 Hz – 4 kHz) for the chosen thickness.
- **Walls** use a locally-reacting admittance calibrated from the measured RT60 (random-incidence absorption → admittance).
- **Rendering**: a ray-marched Metal renderer draws the room in perspective: lit wood floor, gridded walls, speakers on stands, the listener, and every material as shaded geometry with soft shadows and ambient occlusion. The sound field is a volume plus a heat-map painted on every wall and the floor. Orbit, zoom, drag speakers, click surfaces to place materials; near-wall items are ghosted so they never hide the room.
- **Views**: 3-D, floor plan at any height, or side cross-section at any position; live waves or a steady-tone *sound-level map* in dB that shows
  where bass piles up and cancels.
- **Simulated bass response at the listener**, bare room vs room with your materials, overlaid on your measurement.
- **Validated by tests**: rigid-box modes match theory (within 2.5 Hz), wall absorption decays at the theoretical T60, the GPU kernels equal
  the CPU reference (3·10⁻⁸), and the simulated bedroom's peaks (43.6, 87.2, 138.5, 216.7 Hz) match the measurement-side model.
- Valid below about 700 Hz (6 cm grid); it is a bass/room-mode tool, not a ray tracer for highs.

## New in 1.1
- **Visualizer** (sidebar step 4): labelled materials with absorption values, panel thickness, predicted RT60 before/after, and **Hear this room**: music rendered through your current room vs the room with your materials (A/B while it plays).
- **Estimate room size** from the measured bass modes.
- **Accuracy checks**: a trust report on every measurement (SNR, linearity, repeatability between positions, match with room size) and a one-click **self-test** on a virtual room with known answers.

## Reliability guide
| Result | Reliability |
|---|---|
| Mode frequencies | ±1–2 Hz, if the speakers excite them |
| Mode Q / height | approximate (≈ ±2–3 dB) |
| RT60 500 Hz–2 kHz | ≈ ±15 % with ≥ 35 dB decay range (Lundeby truncation) |
| Reflection / flutter timing | good |
| Overall tonal balance, SPL | **not shown as fact** (uncalibrated mic) |
| Before/after improvement | trustworthy |

Laptop speakers cannot produce bass below ~150 Hz; the app warns and marks those bands unreliable.
The 2D wave sandbox is an **illustrative** model (2D, not 3D), not a prediction of your room.

## Build & run
```bash
swift build            # library + app executable
swift test             # DSP, analysis, EQ, simulation and end-to-end tests
./scripts/make_app.sh  # builds build/Resonance.app (release, ad-hoc signed, mic entitlement)
open build/Resonance.app
```
Metal shaders are embedded as source and compiled at launch (`swift build` does not emit a metallib).

## Measurement procedure
1. **Setup**: enter room size, pick your external speakers as output; the built-in mic is used automatically.
2. Set the system volume so the sweep is clearly audible, then leave it alone.
3. Put the Mac at ear height at the listening spot and press **Measure Room (⌘R)**. Repeat at 3–5 nearby positions.
4. **Results** shows health score, modes, RT60/C50/C80 and reflections. **Fix** shows the EQ, live A/B audition and the wave sandbox.
5. **Verify** re-measures one position with the EQ applied and shows the real change.

Clap mode gives RT60 and reflections only and never feeds the EQ. **Simulate Virtual Room** runs the whole pipeline on a synthetic room with no sound.

## Layout
- `Sources/ResonanceKit/DSP`: Farina sweep + inverse filter, FFT deconvolution (vDSP), biquads
- `.../Analysis`: smoothing, baseline, mode detector, Schroeder/Lundeby RT60, C50/C80, reflections, flutter, health score
- `.../EQ`: greedy + coordinate-descent cut-only solver, exports (EqualizerAPO/REW, CamillaDSP, CSV), verifier
- `.../Audio`: built-in-mic capture (AVCaptureSession), output selection, clap detector, vDSP biquad audition engine
- `.../Room`: image-source virtual rooms · `.../Sim`: scene, CPU FDTD reference, Metal FDTD controller
- `Sources/Resonance`: SwiftUI app (NavigationSplitView, inspector, Swift Charts, Metal view)

Algorithm ideas are informed by public work such as [roomeq](https://github.com/dkuku/roomeq), [AutoEQ](https://github.com/pierreaubert/autoeq) and [pyroomacoustics](https://github.com/LCAV/pyroomacoustics); no code was copied.

## Known limits
Clock drift between a USB/DAC output and the built-in mic (≈ 50 ppm) slightly blurs HF detail on long sweeps; bass and RT60 are unaffected.
Microphone/AGC behaviour on macOS cannot be forced off from an app, hence the linearity check.
