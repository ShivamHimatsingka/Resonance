import SwiftUI
import AppKit
import simd
import UniformTypeIdentifiers
import ResonanceKit

enum WorkflowStep: String, CaseIterable, Identifiable {
    case setup = "Setup"
    case measure = "Measure"
    case results = "Results"
    case fix = "Visualizer"
    case verify = "Verify"

    var id: String { rawValue }
    var symbol: String {
        switch self {
        case .setup: return "slider.horizontal.3"
        case .measure: return "waveform.badge.mic"
        case .results: return "chart.xyaxis.line"
        case .fix: return "cube.transparent"
        case .verify: return "checkmark.seal"
        }
    }
}

enum MeasurementMode: String, CaseIterable, Identifiable {
    case sweep = "Sweep"
    case clap = "Clap"
    case demo = "Virtual room"
    var id: String { rawValue }
}

enum SimTool: String, CaseIterable, Identifiable {
    case moveSpeakers = "Move Speakers"
    case moveListener = "Move Listener"
    case panel = "Place Acoustic Panel"
    case bassTrap = "Place Corner Bass Trap"
    case curtain = "Place Heavy Curtain"
    case sofa = "Place Sofa / Soft Furniture"
    case cloud = "Place Ceiling Cloud"
    case desk = "Place Desk / Furniture"
    case window = "Place Glass Window"

    var id: String { rawValue }
    var symbol: String {
        switch self {
        case .moveSpeakers: return "hifispeaker.2"
        case .moveListener: return "laptopcomputer"
        case .panel: return "rectangle.split.3x1"
        case .bassTrap: return "triangle"
        case .curtain: return "curtains.closed"
        case .sofa: return "sofa"
        case .cloud: return "square.dashed"
        case .desk: return "table.furniture"
        case .window: return "rectangle.split.2x1"
        }
    }
    var itemKind: SimItemKind? {
        switch self {
        case .panel: return .acousticPanel
        case .bassTrap: return .bassTrap
        case .curtain: return .curtain
        case .sofa: return .sofa
        case .cloud: return .ceilingCloud
        case .desk: return .desk
        case .window: return .glassWindow
        default: return nil
        }
    }
}

enum ExportFormat: String, CaseIterable, Identifiable {
    case equalizerAPO = "EqualizerAPO / REW (.txt)"
    case camilla = "CamillaDSP (.yml)"
    case csv = "CSV (.csv)"
    var id: String { rawValue }
    var fileExtension: String { self == .equalizerAPO ? "txt" : (self == .camilla ? "yml" : "csv") }
}

@MainActor
final class AppModel: ObservableObject {
    // Workflow
    @Published var step: WorkflowStep = .setup
    @Published var mode: MeasurementMode = .sweep
    @Published var clapTrigger = false

    // Room
    @Published var room = RoomDimensions(length: 3.9, width: 3.2, height: 2.5) {
        didSet {
            guard room != oldValue else { return }
            scene.resize(to: room)
            analysisNeedsRefresh = true
        }
    }
    @Published var demoRoom: VirtualRoom = .smallBedroom
    @AppStorage("useFeet") var useFeet = false

    // Audio
    @Published var outputDevices: [AudioDevice] = []
    @Published var selectedOutputUID: String = ""
    @Published var builtInMic: AudioDevice?
    @AppStorage("sweepSeconds") var sweepSeconds = 10.0
    @Published var outputLevelDB = -12.0
    @AppStorage("linearityCheck") var linearityCheck = true

    // Results
    @Published var records: [MeasurementRecord] = []
    @Published var analysis: AnalysisResult? {
        didSet {
            sim?.baseAlpha = simBaseAlpha
            scheduleSimResponse()
        }
    }
    @Published var solution: PEQSolution?
    @Published var filters: [PEQFilter] = []
    @Published var verification: VerificationResult?
    @Published var verifyPosition = 0
    private var analysisNeedsRefresh = false

    // Progress
    @Published var isBusy = false
    @Published var statusText = "Ready"
    @Published var progress: Double = 0
    @Published var inputLevelDB: Double = -120
    @Published var errorMessage: String?
    @Published var micTestResult: String?
    @Published var micTesting = false
    private var linearityPass = 0

    // Audition
    @Published var auditionRunning = false
    @Published var auditionCorrected = false
    @Published var auditionSource: AuditionSource = .musicLoop
    @Published var auditionLevelDB = -26.0
    @Published var auditionPeak: Float = 0
    private let audition = AuditionEngine()
    private var meterTimer: Timer?

    // Simulator
    @Published var scene: SimScene {
        didSet {
            sim?.scene = scene
            if roomSimBuffers != nil { roomSimStale = true }
            scheduleSimResponse()
        }
    }
    @Published var sliceMode: WaveSliceMode = .volume { didSet { sim?.sliceMode = sliceMode } }
    @Published var volumeDensity = 1.0 { didSet { sim?.volumeDensity = Float(volumeDensity) } }
    @Published var paintSurfaces = true { didSet { sim?.surfaceMix = paintSurfaces ? 0.78 : 0 } }
    private var drag3D: PickResult?
    @Published var sliceFraction = 0.5 { didSet { sim?.sliceFraction = sliceFraction } }
    @Published var displayMode: WaveDisplayMode = .live { didSet { sim?.displayMode = displayMode } }
    @Published var simCurrent: FrequencyResponse?
    @Published var simTreated: FrequencyResponse?
    @Published var simComputing = false
    private var simTask: Task<Void, Never>?
    @Published var materialThickness = 0.10
    @Published var trapLeg = 0.70
    // Room sound simulation
    @Published var roomSimRendering = false
    @Published var roomSimPlaying = false
    @Published var roomSimTreated = true
    @Published var roomSimStale = false
    private var roomSimBuffers: (current: [Float], treated: [Float])?
    // Room size estimate and accuracy self-test
    @Published var roomEstimate: RoomEstimate?
    @Published var estimateMessage: String?
    @Published var selfTest: SelfTestResult?
    @Published var selfTestRunning = false
    @Published var tool: SimTool = .moveListener
    @Published var excitedMode: Double?
    @Published var showRays = true
    @Published var stepsPerFrame = 90.0 { didSet { sim?.stepsPerFrame = Int(stepsPerFrame) } }
    let sim: WaveSimulationController?

    private var task: Task<Void, Never>?
    private var eqTask: Task<Void, Never>?
    private var clapListener: ClapListener?

    init() {
        let initial = RoomDimensions(length: 3.9, width: 3.2, height: 2.5)
        let s = SimScene(room: initial)
        scene = s
        sim = WaveSimulationController(scene: s)
        refreshDevices()
    }

    // MARK: Devices

    func refreshDevices() {
        outputDevices = AudioDevices.outputs()
        builtInMic = AudioDevices.builtInMicrophone()
        if selectedOutputUID.isEmpty || !outputDevices.contains(where: { $0.uid == selectedOutputUID }) {
            // Default to the system output (virtual loopback devices are never auto-selected).
            let virtual = ["blackhole", "loopback", "soundflower", "zoom", "teams", "aggregate", "multi-output"]
            let real = outputDevices.filter { d in !virtual.contains { d.name.lowercased().contains($0) } }
            let sysDefault = AudioDevices.defaultOutput()
            let pick = (sysDefault.flatMap { d in real.contains(d) ? d : nil }) ?? real.first(where: { !$0.isBuiltIn }) ?? real.first ?? outputDevices.first
            selectedOutputUID = pick?.uid ?? ""
        }
    }

    var selectedOutput: AudioDevice? { outputDevices.first { $0.uid == selectedOutputUID } }
    var usingBuiltInSpeakers: Bool { selectedOutput?.isBuiltIn ?? false }

    // MARK: Microphone check

    /// Records 4 s from the built-in mic so the user can confirm permission, level and signal path.
    func testMicrophone() {
        guard !isBusy, !micTesting else { return }
        micTesting = true
        micTestResult = MicCapture.authorizationStatus == .notDetermined ? "Waiting for microphone permission: click Allow in the macOS dialog…" : nil
        inputLevelDB = -120
        Task { [weak self] in
            guard let self else { return }
            defer { self.micTesting = false }
            guard await MicCapture.requestAccess() else { self.errorMessage = CaptureError.permissionDenied.localizedDescription; return }
            let capture = MicCapture(sampleRate: 48000)
            let limiter = RateLimiter(interval: 0.1)
            capture.onBlock = { [weak self] level, _ in
                guard limiter.ready() else { return }
                Task { @MainActor in self?.inputLevelDB = level }
            }
            do {
                try capture.start()
                guard await capture.waitUntilRunning() else { _ = capture.stop(); self.micTestResult = "No audio arrived from the microphone."; return }
                try? await Task.sleep(nanoseconds: 4_000_000_000)
                let samples = capture.stop()
                let peak = Num.db(amplitude: samples.map { abs($0) }.max() ?? 0)
                let rms = Num.db(amplitude: DSPMath.rms(samples))
                if peak < -80 { self.micTestResult = String(format: "Very quiet (peak %.0f dBFS). Check the input volume and that the mic is not muted.", peak) }
                else if peak > -3 { self.micTestResult = String(format: "Clipping (peak %.0f dBFS). Lower the input volume in System Settings → Sound.", peak) }
                else { self.micTestResult = String(format: "Microphone OK: peak %.0f dBFS, average %.0f dBFS.", peak, rms) }
            } catch {
                _ = capture.stop()
                self.errorMessage = error.localizedDescription
            }
        }
    }

    // MARK: Measuring

    func measure() {
        guard !isBusy else { return }
        errorMessage = nil
        step = .measure
        isBusy = true
        progress = 0
        task = Task { [weak self] in
            guard let self else { return }
            await self.performMeasurement()
            self.isBusy = false
        }
    }

    func cancel() {
        task?.cancel()
        statusText = "Cancelled"
        isBusy = false
    }

    /// Shows a clear message while macOS is asking for microphone access (the dialog can hide behind the window).
    private func ensureMicrophoneAccess() async -> Bool {
        switch MicCapture.authorizationStatus {
        case .authorized: return true
        case .notDetermined:
            statusText = "Waiting for microphone permission: click Allow in the macOS dialog…"
            return await MicCapture.requestAccess()
        default:
            errorMessage = CaptureError.permissionDenied.localizedDescription
            return false
        }
    }

    private func performMeasurement() async {
        if mode != .demo, !(await ensureMicrophoneAccess()) {
            if errorMessage == nil { errorMessage = CaptureError.permissionDenied.localizedDescription }
            statusText = "Microphone access needed"
            return
        }
        let index = records.count
        let label = "Position \(index + 1)"
        do {
            var record: MeasurementRecord
            switch (mode, clapTrigger) {
            case (.demo, _):
                statusText = "Simulating a sweep in “\(demoRoom.name)”…"
                progress = 0.2
                var vr = demoRoom
                let offsets: [Double] = [0, 0.3, -0.3, 0.6, -0.6]
                vr.listener.y = min(max(vr.listener.y + offsets[index % offsets.count], 0.3), vr.dimensions.width - 0.3)
                let length = sweepSeconds
                record = await Task.detached(priority: .userInitiated) {
                    AppModel.demoMeasurement(room: vr, sweepSeconds: length, label: label, seed: UInt64(7 + index))
                }.value
            case (_, true):
                statusText = "Waiting for a clap… (needs a quiet room)"
                let listener = ClapListener()
                clapListener = listener
                listener.onLevel = { [weak self] level in Task { @MainActor in self?.inputLevelDB = level } }
                let ir = try await listener.waitForClap()
                statusText = "Analysing clap…"
                record = await Task.detached { MeasurementProcessor.record(from: ir, label: label + " (clap)", source: "Clap impulse, built-in mic") }.value
            default:
                record = try await sweepMeasurement(label: label)
            }
            resonanceLog("model: record processed")
            records.append(record)
            progress = 1
            statusText = "Analysing…"
            await reanalyze(regenerateEQ: true)
            statusText = "Measured \(label)"
            step = .results
        } catch is CancellationError {
            statusText = "Cancelled"
        } catch {
            errorMessage = error.localizedDescription
            statusText = "Measurement failed"
        }
    }

    private func sweepMeasurement(label: String) async throws -> MeasurementRecord {
        let runner = MeasurementRunner(outputDevice: selectedOutput)
        runner.onProgress = { [weak self] p in
            Task { @MainActor in
                guard let self else { return }
                if p.fraction >= 0 {
                    self.statusText = p.phase
                    self.progress = (self.linearityPass == 1 ? 0.5 : 0) + p.fraction * (self.linearityCheck ? 0.5 : 1)
                }
                if p.levelDB > -119, abs(p.levelDB - self.inputLevelDB) > 0.5 { self.inputLevelDB = p.levelDB }
            }
        }
        let amplitude = pow(10, outputLevelDB / 20)
        let length = SweepLength(rawValue: sweepSeconds) ?? .tenSeconds
        statusText = "Measuring \(label)…"
        linearityPass = 0
        let first = try await runner.record(sweepLength: length, level: amplitude)
        resonanceLog("model: first sweep done")
        statusText = "Deconvolving…"
        let device = selectedOutput?.name ?? "default output"
        var record = await Task.detached {
            MeasurementProcessor.process(recording: first.recording, sweep: first.sweep, label: label, source: "Sweep via \(device), built-in mic")
        }.value
        if linearityCheck {
            statusText = "Linearity check (quieter sweep)…"
            linearityPass = 1
            let second = try await runner.record(sweepLength: length, level: amplitude * 0.25)
            let low = await Task.detached {
                MeasurementProcessor.process(recording: second.recording, sweep: second.sweep, label: label + " (low)", source: "")
            }.value
            record.linearity = MeasurementProcessor.linearity(high: record, low: low)
        }
        return record
    }

    nonisolated static func demoMeasurement(room: VirtualRoom, sweepSeconds: Double, label: String, seed: UInt64, eq: [PEQFilter] = []) -> MeasurementRecord {
        let fs = 48000.0
        let sweep = SweepGenerator.make(SweepConfiguration(duration: sweepSeconds, sampleRate: fs))
        var playback = sweep.playbackSignal(leadIn: 0.5, tail: 3.5)
        if !eq.isEmpty { playback = BiquadCascade(filters: eq, sampleRate: fs).process(playback) }
        let rec = room.recording(playback: playback, sampleRate: fs, seed: seed)
        return MeasurementProcessor.process(recording: rec, sweep: sweep, label: label, source: "Virtual room: \(room.name)", eqApplied: !eq.isEmpty)
    }

    func removeRecord(at index: Int) {
        guard records.indices.contains(index) else { return }
        records.remove(at: index)
        Task { await reanalyze(regenerateEQ: true) }
    }

    func clearMeasurements() {
        records.removeAll()
        analysis = nil
        solution = nil
        filters = []
        verification = nil
        audition.setFilters([])
    }

    func reanalyze(regenerateEQ: Bool) async {
        guard !records.isEmpty else { analysis = nil; return }
        let recs = records
        let r = room
        let result = await Task.detached(priority: .userInitiated) { AcousticMetricsAnalyzer.analyze(records: recs, room: r) }.value
        analysis = result
        analysisNeedsRefresh = false
        if regenerateEQ { generateEQ() }
    }

    func refreshIfNeeded() {
        if analysisNeedsRefresh { Task { await reanalyze(regenerateEQ: true) } }
    }

    // MARK: Auto-PEQ

    func generateEQ() {
        guard let a = analysis else { solution = nil; filters = []; return }
        eqTask?.cancel()
        eqTask = Task { [weak self] in
            let s = await Task.detached(priority: .userInitiated) {
                AutoPEQSolver.solve(response: a.response, baseline: a.baseline, bandSNRs: a.averagedBandSNR)
            }.value
            guard let self, !Task.isCancelled else { return }
            self.solution = s
            self.filters = s.filters
            self.audition.setFilters(self.filters)
        }
    }

    func updateFilterToggle() {
        guard let a = analysis, let s = solution else { return }
        var updated = s
        updated.filters = filters
        let freqs = a.response.frequencies
        updated.correctionCurve = freqs.map { f in filters.filter { $0.enabled }.reduce(0.0) { $0 + $1.coefficients(sampleRate: 48000).magnitudeDB(at: f, sampleRate: 48000) } }
        solution = updated
        audition.setFilters(filters)
    }

    var predictedResponse: FrequencyResponse? {
        guard let a = analysis, let s = solution else { return nil }
        return s.predicted(from: a.response)
    }

    // MARK: Audition

    func toggleAudition() {
        if auditionRunning {
            audition.stop()
            auditionRunning = false
            meterTimer?.invalidate()
        } else {
            do {
                audition.levelDB = auditionLevelDB
                audition.corrected = auditionCorrected
                try audition.start(source: auditionSource, outputDevice: selectedOutput, filters: filters)
                auditionRunning = true
                meterTimer = Timer.scheduledTimer(withTimeInterval: 0.08, repeats: true) { [weak self] _ in
                    Task { @MainActor in self?.auditionPeak = self?.audition.takePeak() ?? 0 }
                }
            } catch {
                errorMessage = "Audition failed: \(error.localizedDescription)"
            }
        }
    }

    func setAuditionCorrected(_ on: Bool) {
        auditionCorrected = on
        audition.corrected = on
    }

    func setAuditionLevel(_ db: Double) {
        auditionLevelDB = db
        audition.levelDB = db
    }

    func changeAuditionSource(_ source: AuditionSource) {
        auditionSource = source
        if auditionRunning { toggleAudition(); toggleAudition() }
    }

    // MARK: Verify

    func verify() {
        guard !isBusy, let a = analysis, let s = solution, records.indices.contains(verifyPosition) else { return }
        errorMessage = nil
        isBusy = true
        progress = 0
        task = Task { [weak self] in
            guard let self else { return }
            defer { self.isBusy = false }
            do {
                let before = self.records[self.verifyPosition]
                let active = self.filters.filter { $0.enabled }
                var after: MeasurementRecord
                let label = before.label + " + EQ"
                if self.mode == .demo {
                    self.statusText = "Simulating sweep with the EQ applied…"
                    var vr = self.demoRoom
                    let offsets: [Double] = [0, 0.3, -0.3, 0.6, -0.6]
                    vr.listener.y = min(max(vr.listener.y + offsets[self.verifyPosition % offsets.count], 0.3), vr.dimensions.width - 0.3)
                    let length = self.sweepSeconds
                    let seed = UInt64(100 + self.verifyPosition)
                    after = await Task.detached { AppModel.demoMeasurement(room: vr, sweepSeconds: length, label: label, seed: seed, eq: active) }.value
                } else {
                    self.statusText = "Measuring again with the EQ applied (same position)…"
                    let runner = MeasurementRunner(outputDevice: self.selectedOutput)
                    runner.onProgress = { [weak self] p in
                        Task { @MainActor in
                            guard let self else { return }
                            if p.fraction >= 0 { self.progress = p.fraction }
                            if p.levelDB > -119 { self.inputLevelDB = p.levelDB }
                        }
                    }
                    let length = SweepLength(rawValue: self.sweepSeconds) ?? .tenSeconds
                    let out = try await runner.record(sweepLength: length, level: pow(10, self.outputLevelDB / 20), eq: active)
                    after = await Task.detached { MeasurementProcessor.process(recording: out.recording, sweep: out.sweep, label: label, source: "Sweep through Auto-PEQ", eqApplied: true) }.value
                }
                let modes = a.modes
                self.verification = Verifier.verify(before: before, after: after, solution: s, modes: modes)
                self.statusText = "Verification complete"
                self.step = .verify
            } catch {
                self.errorMessage = error.localizedDescription
                self.statusText = "Verification failed"
            }
        }
    }

    // MARK: Export

    func exportEQ(_ format: ExportFormat) {
        let active = filters.filter { $0.enabled }
        guard !active.isEmpty else { errorMessage = "There are no active EQ filters to export."; return }
        let text: String
        switch format {
        case .equalizerAPO: text = PEQExport.equalizerAPO(active)
        case .camilla: text = PEQExport.camillaDSP(active)
        case .csv: text = PEQExport.csv(active)
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Resonance-PEQ.\(format.fileExtension)"
        panel.allowedContentTypes = [UTType(filenameExtension: format.fileExtension) ?? .plainText]
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            do { try text.write(to: url, atomically: true, encoding: .utf8) } catch {
                Task { @MainActor in self.errorMessage = "Could not save: \(error.localizedDescription)" }
            }
        }
    }

    // MARK: Simulator actions

    func applyPreset(_ preset: VirtualRoom?) {
        guard let preset else {
            if mode == .demo { clearMeasurements() }   // never mix virtual and real positions
            mode = .sweep
            return
        }
        mode = .demo
        clapTrigger = false
        demoRoom = preset
        room = preset.dimensions
        var s = SimScene(room: preset.dimensions)
        s.speakers = [SIMD2(preset.source.x, preset.source.y), SIMD2(preset.source.x, preset.dimensions.width - preset.source.y)]
        s.listener = SIMD2(preset.listener.x, preset.listener.y)
        scene = s
        clearMeasurements()
    }

    func place(_ kind: SimItemKind, near p: SIMD2<Double>, centerZ: Double? = nil, undo: UndoManager?) {
        let item = scene.makeItem(kind, near: p, thickness: kind == .acousticPanel ? materialThickness : (kind == .bassTrap ? trapLeg : nil), centerZ: centerZ)
        addItems([item], undo: undo)
    }

    func addItems(_ items: [SimItem], undo: UndoManager?) {
        let ids = items.map { $0.id }
        scene.items.append(contentsOf: items)
        undo?.registerUndo(withTarget: self) { target in
            target.scene.items.removeAll { ids.contains($0.id) }
        }
        undo?.setActionName("Add Treatment")
    }

    // MARK: 3-D view interaction

    /// Mouse down in the 3-D view: returns true when a speaker or the listener was grabbed.
    func volumeMouseDown(_ n: SIMD2<Double>, size: CGSize) -> Bool {
        guard let sim else { return false }
        let r = sim.pick(normalized: n, viewSize: size)
        switch r {
        case .speaker, .listener: drag3D = r; return true
        default: drag3D = nil; return false
        }
    }

    func volumeObjectDrag(_ n: SIMD2<Double>, size: CGSize) {
        guard let sim, let target = drag3D else { return }
        switch target {
        case .speaker(let i):
            if let g = sim.groundPoint(normalized: n, viewSize: size, height: scene.speakerHeight) { scene.speakers[i] = scene.clamped(g) }
        case .listener:
            if let g = sim.groundPoint(normalized: n, viewSize: size, height: scene.listenerHeight) { scene.listener = scene.clamped(g) }
        default: break
        }
    }

    func volumeMouseUp() {
        if drag3D != nil { sim?.resetField() }
        drag3D = nil
    }

    /// A click (no drag) on a wall, the floor or the ceiling places the selected material there.
    func volumeClick(_ n: SIMD2<Double>, size: CGSize, undo: UndoManager?) {
        guard let sim, let kind = tool.itemKind else { return }
        if case .surface(let point, _) = sim.pick(normalized: n, viewSize: size) {
            place(kind, near: SIMD2(point.x, point.y), centerZ: point.z, undo: undo)
        }
    }

    func clearTreatments(undo: UndoManager?) {
        let old = scene.items
        guard !old.isEmpty else { return }
        scene.items = []
        undo?.registerUndo(withTarget: self) { target in target.scene.items = old }
        undo?.setActionName("Clear Treatments")
    }

    func preview(_ hint: PlacementHint, undo: UndoManager?) {
        let items = TreatmentPlanner.items(for: hint, scene: scene)
        let fresh = items.filter { new in !scene.items.contains { $0.kind == new.kind && simd_distance($0.center, new.center) < 0.4 } }
        addItems(fresh, undo: undo)
        step = .fix
        sim?.resetField()
    }

    func exciteMode(_ frequency: Double?) {
        excitedMode = frequency
        if let f = frequency {
            sim?.excitation = .tone(f)
            displayMode = .levelMap
        } else {
            sim?.excitation = .pulses
            displayMode = .live
        }
        sim?.resetField()
    }

    // MARK: 3-D simulation

    /// Statistical absorption of the room surfaces: from the measured RT60 when there is one.
    var simBaseAlpha: Double { RoomAuralizer.baseAlpha(room: room, measuredRT60: analysis?.reverb.midBandRT60) }
    var simGridDX: Double { sim?.grid.dx ?? 0.06 }
    var simMaxFrequency: Double { sim?.grid.maxFrequency ?? 0 }

    /// Simulates the bass response at the listener for the bare room and the room with materials (debounced).
    func scheduleSimResponse(delay: Double = 0.9) {
        guard let sim else { return }
        simTask?.cancel()
        simTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
            guard !Task.isCancelled, let self else { return }
            self.simComputing = true
            let sc = self.scene, alpha = self.simBaseAlpha
            var bare = sc
            bare.items = []
            let (a, b) = await Task.detached(priority: .userInitiated) { () -> (FrequencyResponse?, FrequencyResponse?) in
                let a = sim.simulateResponse(scene: bare, baseAlpha: alpha)
                let b = sc.items.isEmpty ? a : sim.simulateResponse(scene: sc, baseAlpha: alpha)
                return (a, b)
            }.value
            guard !Task.isCancelled else { return }
            self.simCurrent = a
            self.simTreated = b
            self.simComputing = false
        }
    }

    // MARK: Room size estimate

    func estimateRoomSize() {
        guard let a = analysis else { estimateMessage = "Measure the room first."; return }
        if let e = RoomSizeEstimator.estimate(modes: a.modes, reliableFrom: a.reliableFromHz) {
            roomEstimate = e
            estimateMessage = nil
        } else {
            roomEstimate = nil
            estimateMessage = "Not enough reliable bass peaks to estimate the size (need at least 3). Measure through speakers that reproduce bass, or enter the size by hand."
        }
    }

    func applyRoomEstimate() {
        guard let e = roomEstimate else { return }
        room = e.dimensions
        roomEstimate = nil
        Task { await reanalyze(regenerateEQ: true) }
    }

    // MARK: Accuracy self-test

    func runSelfTest() {
        guard !selfTestRunning else { return }
        selfTestRunning = true
        Task { [weak self] in
            let r = await Task.detached(priority: .userInitiated) { AccuracySelfTest.run() }.value
            self?.selfTest = r
            self?.selfTestRunning = false
        }
    }

    // MARK: Hear the room

    var predictedRT60: (before: Double, after: Double) {
        RoomAuralizer.predictedRT60(room: room, measuredRT60: analysis?.reverb.midBandRT60, items: scene.items)
    }

    /// Renders the music through the current room and through the room with your treatments, then loops it with an A/B switch.
    func playRoomSim() {
        guard !roomSimRendering else { return }
        roomSimRendering = true
        if auditionRunning { toggleAudition() }
        let r = room, sc = scene, rt = analysis?.reverb.midBandRT60
        Task { [weak self] in
            let bufs = await Task.detached(priority: .userInitiated) {
                RoomAuralizer.auralize(room: r, scene: sc, measuredRT60: rt, sampleRate: 48000)
            }.value
            guard let self else { return }
            self.roomSimBuffers = bufs
            self.roomSimStale = false
            self.roomSimRendering = false
            self.startRoomSim()
        }
    }

    private func startRoomSim() {
        guard let b = roomSimBuffers else { return }
        do {
            audition.levelDB = auditionLevelDB
            audition.corrected = roomSimTreated
            try audition.start(source: .room(current: b.current, treated: b.treated, sampleRate: 48000), outputDevice: selectedOutput, filters: [])
            roomSimPlaying = true
        } catch { errorMessage = "Playback failed: \(error.localizedDescription)" }
    }

    func stopRoomSim() {
        audition.stop()
        roomSimPlaying = false
    }

    func setRoomSimTreated(_ on: Bool) {
        roomSimTreated = on
        audition.corrected = on
    }

    // MARK: Formatting

    func formatLength(_ meters: Double) -> String {
        useFeet ? String(format: "%.1f ft", meters * 3.28084) : String(format: "%.2f m", meters)
    }
}
