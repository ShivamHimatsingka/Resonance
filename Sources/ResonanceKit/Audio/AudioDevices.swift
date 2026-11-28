import Foundation
import CoreAudio

public struct AudioDevice: Identifiable, Hashable {
    public var id: AudioObjectID
    public var uid: String
    public var name: String
    public var hasOutput: Bool
    public var hasInput: Bool
    public var isBuiltIn: Bool
    public var nominalSampleRate: Double
}

public enum AudioDevices {
    private static func address(_ selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> AudioObjectPropertyAddress {
        AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    }

    private static func streamCount(_ id: AudioObjectID, scope: AudioObjectPropertyScope) -> Int {
        var addr = address(kAudioDevicePropertyStreams, scope: scope)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &addr, 0, nil, &size) == noErr else { return 0 }
        return Int(size) / MemoryLayout<AudioObjectID>.size
    }

    private static func stringProperty(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String {
        var addr = address(selector)
        var cf: CFString = "" as CFString
        var size = UInt32(MemoryLayout<CFString>.size)
        let status = withUnsafeMutablePointer(to: &cf) { AudioObjectGetPropertyData(id, &addr, 0, nil, &size, $0) }
        return status == noErr ? cf as String : ""
    }

    public static func all() -> [AudioDevice] {
        var addr = address(kAudioHardwarePropertyDevices)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr else { return [] }
        var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids) == noErr else { return [] }
        return ids.compactMap { id in
            let out = streamCount(id, scope: kAudioObjectPropertyScopeOutput) > 0
            let inp = streamCount(id, scope: kAudioObjectPropertyScopeInput) > 0
            guard out || inp else { return nil }
            var transport: UInt32 = 0
            var tsize = UInt32(MemoryLayout<UInt32>.size)
            var taddr = address(kAudioDevicePropertyTransportType)
            _ = AudioObjectGetPropertyData(id, &taddr, 0, nil, &tsize, &transport)
            var rate: Float64 = 48000
            var rsize = UInt32(MemoryLayout<Float64>.size)
            var raddr = address(kAudioDevicePropertyNominalSampleRate)
            _ = AudioObjectGetPropertyData(id, &raddr, 0, nil, &rsize, &rate)
            return AudioDevice(id: id, uid: stringProperty(id, kAudioDevicePropertyDeviceUID),
                               name: stringProperty(id, kAudioObjectPropertyName), hasOutput: out, hasInput: inp,
                               isBuiltIn: transport == kAudioDeviceTransportTypeBuiltIn, nominalSampleRate: rate)
        }
    }

    public static func outputs() -> [AudioDevice] { all().filter { $0.hasOutput } }

    public static func defaultOutput() -> AudioDevice? {
        var addr = address(kAudioHardwarePropertyDefaultOutputDevice)
        var id = AudioObjectID(0)
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &id) == noErr else { return nil }
        return all().first { $0.id == id }
    }

    /// The Mac's own microphone (transport type built-in with input streams).
    public static func builtInMicrophone() -> AudioDevice? {
        all().first { $0.hasInput && $0.isBuiltIn }
    }
}
