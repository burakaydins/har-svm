import XCTest
@testable import HARCore

/// Swift ile Python aynı pencerede aynı sonucu vermeli.
final class ParityTests: XCTestCase {
    private struct Fixture: Decodable {
        let window: [[Double]]
        let features: [Double]
        let scores: [Double]
        let label: Int
    }

    private func fixtures() throws -> [Fixture] {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "fixtures", withExtension: "json"))
        return try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
    }

    func testFeaturesMatchPython() throws {
        for fixture in try fixtures() {
            let features = Features.extract(fixture.window)
            XCTAssertEqual(features.count, fixture.features.count)
            for (index, (swift, python)) in zip(features, fixture.features).enumerated() {
                XCTAssertEqual(swift, python, accuracy: 1e-6, "öznitelik \(index)")
            }
        }
    }

    func testScoresMatchPython() throws {
        let classifier = try Classifier()
        for fixture in try fixtures() {
            let scores = classifier.scores(for: Features.extract(fixture.window))
            for (swift, python) in zip(scores, fixture.scores) {
                XCTAssertEqual(swift, python, accuracy: 1e-5)
            }
        }
    }

    func testWindowingOverlapsByHalf() {
        var windowing = Windowing()
        let starts = (0..<256).compactMap { windowing.add([Double($0), 0, 0, 0, 0, 0])?.first?.first }
        XCTAssertEqual(starts, [0, 64, 128])
    }

    func testFlatPhoneMatchesDatasetSign() {
        let sample = trainingSample(gravity: (0, 0, -1), userAcceleration: (0, 0, 0), rotationRate: (0, 0, 0))
        XCTAssertEqual(sample[2], 1)
    }
}
