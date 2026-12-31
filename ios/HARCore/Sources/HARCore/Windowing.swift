/// Gelen örnekleri %50 örtüşen 128'lik pencerelere böler.
public struct Windowing: Sendable {
    private var samples: [[Double]] = []

    public init() {}

    public mutating func add(_ sample: [Double]) -> [[Double]]? {
        samples.append(sample)
        guard samples.count == Features.windowSize else { return nil }
        let window = samples
        samples.removeFirst(Features.windowSize / 2)
        return window
    }

    public mutating func reset() {
        samples = []
    }
}

/// CoreMotion değerlerini eğitim verisinin işaret düzenine çevirir.
/// iOS'ta masada düz duran telefonda yerçekimi z = -1, veri setinde ise +1.
public func trainingSample(
    gravity: (x: Double, y: Double, z: Double),
    userAcceleration: (x: Double, y: Double, z: Double),
    rotationRate: (x: Double, y: Double, z: Double)
) -> [Double] {
    [
        -(gravity.x + userAcceleration.x),
        -(gravity.y + userAcceleration.y),
        -(gravity.z + userAcceleration.z),
        rotationRate.x, rotationRate.y, rotationRate.z,
    ]
}
