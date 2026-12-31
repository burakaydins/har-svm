import SwiftUI

@main
struct HARApp: App {
    @State private var motion = MotionModel()

    var body: some Scene {
        WindowGroup {
            TabView {
                LiveView()
                    .tabItem { Label("Canlı", systemImage: "figure.walk") }
                RecordView()
                    .tabItem { Label("Kayıt", systemImage: "record.circle") }
            }
            .environment(motion)
        }
    }
}
