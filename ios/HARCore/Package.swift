// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "HARCore",
    platforms: [.iOS(.v17), .macOS(.v13)],
    products: [.library(name: "HARCore", targets: ["HARCore"])],
    targets: [
        .target(name: "HARCore", resources: [.process("Resources")]),
        .testTarget(name: "HARCoreTests", dependencies: ["HARCore"], resources: [.process("Resources")]),
    ]
)
