// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "Resonance",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "ResonanceKit", targets: ["ResonanceKit"]),
        .executable(name: "Resonance", targets: ["Resonance"])
    ],
    targets: [
        .target(name: "ResonanceKit"),
        .executableTarget(name: "Resonance", dependencies: ["ResonanceKit"]),
        .testTarget(name: "ResonanceTests", dependencies: ["ResonanceKit"])
    ]
)
