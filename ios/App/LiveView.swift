import HARCore
import SwiftUI

extension Activity {
    var symbol: String {
        ["figure.walk", "figure.stairs", "figure.stairs", "figure.seated.side", "figure.stand", "bed.double"][rawValue]
    }
}

struct LiveView: View {
    @Environment(MotionModel.self) private var motion

    var body: some View {
        @Bindable var motion = motion
        NavigationStack {
            List {
                Section {
                    VStack(spacing: 12) {
                        Image(systemName: motion.current?.symbol ?? "sensor")
                            .font(.system(size: 72))
                            .frame(height: 90)
                        Text(motion.current?.title ?? (motion.mode == .live ? "Dinleniyor…" : "Hazır"))
                            .font(.title.bold())
                        if motion.mode == .demo {
                            Text("Demo: veri setinden örnekler")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 24)
                }

                Section {
                    if motion.mode == .live || motion.mode == .demo {
                        Button("Durdur", role: .destructive) { motion.stop() }
                    } else {
                        Button("Başlat") { motion.startLive() }
                        Button("Demo modu") { motion.startDemo() }
                    }
                } footer: {
                    Text("Telefonu belinize yatay takın: güç düğmesi yukarıda, ekran dışa dönük. Ölçüm yalnızca uygulama açıkken yapılır.")
                }
                .disabled(motion.mode == .recording)

                Section("Bugün") {
                    if motion.totals.isEmpty {
                        Text("Henüz kayıt yok").foregroundStyle(.secondary)
                    }
                    ForEach(Activity.allCases, id: \.self) { activity in
                        if let seconds = motion.totals[activity] {
                            LabeledContent {
                                Text(Duration.seconds(seconds), format: .units(allowed: [.hours, .minutes, .seconds]))
                            } label: {
                                Label(activity.title, systemImage: activity.symbol)
                            }
                        }
                    }
                }
            }
            .navigationTitle("Hareket")
            .alert(motion.message ?? "", isPresented: Binding(
                get: { motion.message != nil },
                set: { if !$0 { motion.message = nil } }
            )) {
                Button("Tamam") {}
            }
        }
    }
}
