import CoreMotion
import HARCore
import Observation
import UIKit

/// Sensörü okur, pencereleri sınıflandırır ve ham veriyi kaydeder.
@MainActor
@Observable
final class MotionModel {
    enum Mode { case idle, live, demo, recording }

    private(set) var mode = Mode.idle
    private(set) var current: Activity?
    private(set) var totals: [Activity: Double] = [:]
    private(set) var recordedSamples = 0
    private(set) var recordings: [URL] = []
    var message: String?

    private let manager = CMMotionManager()
    private var classifier = try? Classifier()
    private var windowing = Windowing()
    private var demoTask: Task<Void, Never>?
    private var rows: [String] = []
    private var recordingName = ""
    private var day = ""

    /// Pencereler yarı yarıya örtüştüğü için her tahmin 1,28 saniyelik yeni veri demek.
    private let secondsPerWindow = Double(Features.windowSize / 2) / Features.sampleRate
    private let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]

    init() {
        loadTotals()
        loadRecordings()
    }

    func startLive() {
        guard classifier != nil else {
            message = "Model yüklenemedi."
            return
        }
        start(.live) { [weak self] sample in
            guard let self, let window = windowing.add(sample) else { return }
            classify(window)
            addToTotals()
        }
    }

    /// Sensör olmayan yerde (simülatör) modeli veri setinden örneklerle gösterir.
    func startDemo() {
        stop()
        mode = .demo
        let windows = demoWindows()
        demoTask = Task { [weak self] in
            var index = 0
            while !Task.isCancelled, !windows.isEmpty {
                self?.classifier?.reset()
                self?.classify(windows[index % windows.count])
                index += 1
                try? await Task.sleep(for: .seconds(1.28))
            }
        }
    }

    func startRecording(label: Activity, position: String) {
        rows = ["t,ax,ay,az,gx,gy,gz,label,position"]
        recordedSamples = 0
        recordingName = "\(Int(Date().timeIntervalSince1970))_\(label.rawValue)_\(position).csv"
        start(.recording) { [weak self] sample in
            guard let self else { return }
            let time = Double(recordedSamples) / Features.sampleRate
            let values = sample.map { String(format: "%.6f", $0) }.joined(separator: ",")
            rows.append("\(String(format: "%.2f", time)),\(values),\(label.rawValue),\(position)")
            recordedSamples += 1
        }
    }

    func stop() {
        if mode == .recording, recordedSamples > 0 {
            let url = documents.appendingPathComponent(recordingName)
            do {
                try rows.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
            } catch {
                message = "Kayıt yazılamadı: \(error.localizedDescription)"
            }
            loadRecordings()
        }
        manager.stopDeviceMotionUpdates()
        demoTask?.cancel()
        demoTask = nil
        windowing.reset()
        classifier?.reset()
        current = nil
        mode = .idle
        UIApplication.shared.isIdleTimerDisabled = false
    }

    func delete(_ url: URL) {
        try? FileManager.default.removeItem(at: url)
        loadRecordings()
    }

    private func start(_ newMode: Mode, handle: @escaping @MainActor ([Double]) -> Void) {
        stop()
        guard manager.isDeviceMotionAvailable else {
            message = "Bu cihazda hareket sensörü yok. Demo modunu deneyebilirsiniz."
            return
        }
        mode = newMode
        // uygulama arka planda sensör okuyamıyor, ekran açık kalmalı
        UIApplication.shared.isIdleTimerDisabled = true
        manager.deviceMotionUpdateInterval = 1 / Features.sampleRate
        manager.startDeviceMotionUpdates(to: .main) { motion, _ in
            guard let motion else { return }
            let sample = trainingSample(
                gravity: (motion.gravity.x, motion.gravity.y, motion.gravity.z),
                userAcceleration: (motion.userAcceleration.x, motion.userAcceleration.y, motion.userAcceleration.z),
                rotationRate: (motion.rotationRate.x, motion.rotationRate.y, motion.rotationRate.z)
            )
            MainActor.assumeIsolated { handle(sample) }
        }
    }

    private func classify(_ window: [[Double]]) {
        current = classifier?.predict(window: window)
    }

    private static func today() -> String {
        Date().formatted(.iso8601.year().month().day())
    }

    private func loadTotals() {
        day = Self.today()
        let stored = UserDefaults.standard.dictionary(forKey: "totals-\(day)") as? [String: Double] ?? [:]
        totals = Dictionary(uniqueKeysWithValues: stored.compactMap { key, value in
            Int(key).flatMap(Activity.init).map { ($0, value) }
        })
    }

    private func addToTotals() {
        if day != Self.today() { loadTotals() }
        guard let current else { return }
        totals[current, default: 0] += secondsPerWindow
        let stored = Dictionary(uniqueKeysWithValues: totals.map { (String($0.key.rawValue), $0.value) })
        UserDefaults.standard.set(stored, forKey: "totals-\(day)")
    }

    private func loadRecordings() {
        let files = (try? FileManager.default.contentsOfDirectory(at: documents, includingPropertiesForKeys: nil)) ?? []
        recordings = files.filter { $0.pathExtension == "csv" }.sorted { $0.lastPathComponent > $1.lastPathComponent }
    }
}
