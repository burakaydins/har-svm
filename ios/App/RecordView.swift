import HARCore
import SwiftUI

/// Modeli iPhone'da sınamak için etiketli ham veri toplar.
struct RecordView: View {
    @Environment(MotionModel.self) private var motion
    @State private var label = Activity.walking
    @State private var position = "bel"

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Picker("Aktivite", selection: $label) {
                        ForEach(Activity.allCases, id: \.self) { Text($0.title).tag($0) }
                    }
                    Picker("Telefonun yeri", selection: $position) {
                        ForEach(["bel", "cep", "el"], id: \.self) { Text($0.capitalized).tag($0) }
                    }
                }
                .disabled(motion.mode == .recording)

                Section {
                    if motion.mode == .recording {
                        LabeledContent("Kaydediliyor", value: "\(motion.recordedSamples / 50) sn")
                        Button("Bitir ve kaydet", role: .destructive) { motion.stop() }
                    } else {
                        Button("Kaydı başlat") { motion.startRecording(label: label, position: position) }
                            .disabled(motion.mode == .live)
                    }
                } footer: {
                    Text("Her kayıtta tek bir aktivite yapın, en az 30 saniye sürsün.")
                }

                Section("Kayıtlar") {
                    ForEach(motion.recordings, id: \.self) { url in
                        ShareLink(item: url) {
                            Text(url.deletingPathExtension().lastPathComponent)
                        }
                        .swipeActions {
                            Button("Sil", role: .destructive) { motion.delete(url) }
                        }
                    }
                }
            }
            .navigationTitle("Veri kaydı")
        }
    }
}
