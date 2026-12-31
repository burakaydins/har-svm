import Foundation

public enum Activity: Int, CaseIterable, Sendable, Codable {
    case walking, upstairs, downstairs, sitting, standing, laying

    public var title: String {
        ["Yürüme", "Merdiven çıkma", "Merdiven inme", "Oturma", "Ayakta durma", "Uzanma"][rawValue]
    }
}

/// `train_ios.py` ile eğitilen doğrusal SVM (bire karşı hepsi).
public struct Classifier: Sendable {
    private struct Model: Decodable, Sendable {
        let mean: [Double]
        let scale: [Double]
        let weights: [[Double]]
        let bias: [Double]
        let smoothing: Int
    }

    private let model: Model
    private var history: [[Double]] = []

    public init() throws {
        guard let url = Bundle.module.url(forResource: "model", withExtension: "json") else {
            throw CocoaError(.fileNoSuchFile)
        }
        model = try JSONDecoder().decode(Model.self, from: Data(contentsOf: url))
    }

    public func scores(for features: [Double]) -> [Double] {
        let scaled = features.indices.map { (features[$0] - model.mean[$0]) / model.scale[$0] }
        return model.weights.indices.map { c in
            zip(model.weights[c], scaled).reduce(model.bias[c]) { $0 + $1.0 * $1.1 }
        }
    }

    public mutating func predict(window: [[Double]]) -> Activity {
        history.append(scores(for: Features.extract(window)))
        history = Array(history.suffix(model.smoothing))
        let totals = history[0].indices.map { c in history.reduce(0) { $0 + $1[c] } }
        let best = totals.indices.max { totals[$0] < totals[$1] } ?? 0
        return Activity(rawValue: best) ?? .standing
    }

    public mutating func reset() {
        history = []
    }
}

/// Uygulamadaki demo modu için veri setinden alınmış örnek pencereler.
public func demoWindows() -> [[[Double]]] {
    guard let url = Bundle.module.url(forResource: "demo", withExtension: "json"),
          let data = try? Data(contentsOf: url) else { return [] }
    return (try? JSONDecoder().decode([[[Double]]].self, from: data)) ?? []
}
