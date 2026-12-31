import Foundation

/// `features.py` dosyasının birebir karşılığı.
public enum Features {
    public static let windowSize = 128
    public static let sampleRate = 50.0
    private static let bands = [1..<8, 8..<21, 21..<65]

    private static let cosines = (0..<windowSize).map { cos(2 * .pi * Double($0) / Double(windowSize)) }
    private static let sines = (0..<windowSize).map { sin(2 * .pi * Double($0) / Double(windowSize)) }

    /// - Parameter window: 128 örnek; her örnek [ax, ay, az, gx, gy, gz].
    public static func extract(_ window: [[Double]]) -> [Double] {
        precondition(window.count == windowSize, "pencere 128 örnek olmalı")
        let channels = (0..<6).map { c in window.map { $0[c] } }
        let gravity = (0..<3).map { mean(channels[$0]) }
        let body = window.map { s in norm(s[0] - gravity[0], s[1] - gravity[1], s[2] - gravity[2]) }
        let rotation = window.map { norm($0[3], $0[4], $0[5]) }
        let jerk = window.indices.map { i in
            let previous = window[max(i - 1, 0)]
            return norm(window[i][0] - previous[0], window[i][1] - previous[1], window[i][2] - previous[2])
        }

        var out = (channels + [body, rotation, jerk]).flatMap(stats)
        for first in [0, 3] {
            for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                out.append(correlation(channels[first + i], channels[first + j]))
            }
        }
        let length = norm(gravity[0], gravity[1], gravity[2]) + 1e-12
        out += gravity.map { $0 / length }
        return out
    }

    private static func mean(_ x: [Double]) -> Double {
        x.reduce(0, +) / Double(x.count)
    }

    private static func norm(_ x: Double, _ y: Double, _ z: Double) -> Double {
        (x * x + y * y + z * z).squareRoot()
    }

    private static func stats(_ x: [Double]) -> [Double] {
        let average = mean(x)
        let centered = x.map { $0 - average }
        let ordered = x.sorted()
        var power = spectrum(centered)
        power[0] = 0
        let total = power.reduce(0, +)
        let entropy = -power.reduce(0) { sum, p in
            let share = p / (total + 1e-12)
            return sum + share * log(share + 1e-12)
        }
        let peak = power.indices.max { power[$0] < power[$1] } ?? 0

        return [
            average,
            mean(centered.map { $0 * $0 }).squareRoot(),
            mean(centered.map(abs)),
            ordered[0],
            ordered[ordered.count - 1],
            ordered[96] - ordered[32],
            mean(x.map { $0 * $0 }),
        ]
        + bands.map { power[$0].reduce(0, +) }
        + [Double(peak) * sampleRate / Double(windowSize), entropy]
    }

    /// 65 frekans kutusu için güç. 128 örnekte düz DFT fazlasıyla hızlı.
    private static func spectrum(_ x: [Double]) -> [Double] {
        (0...windowSize / 2).map { k in
            var real = 0.0, imaginary = 0.0
            for (n, value) in x.enumerated() {
                let angle = (k * n) % windowSize
                real += value * cosines[angle]
                imaginary -= value * sines[angle]
            }
            return (real * real + imaginary * imaginary) / Double(windowSize)
        }
    }

    private static func correlation(_ a: [Double], _ b: [Double]) -> Double {
        let meanA = mean(a), meanB = mean(b)
        var product = 0.0, squareA = 0.0, squareB = 0.0
        for (x, y) in zip(a, b) {
            product += (x - meanA) * (y - meanB)
            squareA += (x - meanA) * (x - meanA)
            squareB += (y - meanB) * (y - meanB)
        }
        return product / ((squareA * squareB).squareRoot() + 1e-12)
    }
}
