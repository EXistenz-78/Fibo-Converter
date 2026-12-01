import FiboCore
import SwiftUI

@MainActor @Observable
final class VAEModel {
  var input: URL? {
    didSet {
      UserDefaults.standard.set(input?.path, forKey: "vaeInput")
      if let input, input != oldValue { name = input.deletingPathExtension().lastPathComponent }
    }
  }
  var name = ""
  var family: VAEFamily = .h3Image
  let run = RunController()
  var settings: Settings { Settings.shared }

  init() {}

  var neededBytes: Int64 { 3_000_000_000 }
  var problem: String? {
    guard let input else { return "Choose the VAE file." }
    guard let models = settings.modelsFolder else { return "Choose the models folder." }
    return VAEConversion.problem(input: input, family: family, name: name, models: models)
  }
  var canStart: Bool { problem == nil && Settings.helpersFolder != nil && !run.isRunning }

  func start() {
    guard canStart, let input, let models = settings.modelsFolder, let helpers = Settings.helpersFolder,
      let file = VAEConversion.fileName(for: name)
    else { return }
    let work = models.appendingPathComponent("_vae-work")
    let job = VAEJob(input: input, name: name, family: family, models: models, work: work, helpers: helpers)
    run.start(
      reason: "Converting a VAE", work: work, steps: VAEConversion.steps(job),
      success: "Done: \(file). In DT Hub, refresh the model list, then choose it in the Models tab.")
  }
}

struct VAEView: View {
  @State private var model = VAEModel()

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            Text(
              "Converts another VAE (a safetensors file) for a model you already have. It is only added to the models folder: custom.json is not changed. The VAE follows the licence of the model it was made for and the terms of whoever published it."
            )
            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            PathRow(
              title: "VAE file (safetensors)", url: model.input,
              choose: { chooseFile(model.input, extensions: ["safetensors"]) { model.input = $0 } })
            Picker("Made for", selection: $model.family) {
              ForEach(VAEFamily.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.radioGroup)
            TextField("Name", text: $model.name)
            if let file = VAEConversion.fileName(for: model.name) {
              Text(file).font(.caption.monospaced()).foregroundStyle(.secondary)
            }
          }.padding(4)
        } label: { Label("1. File", systemImage: "doc") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            ModelsFolderRow(needed: model.neededBytes)
            if Settings.helpersFolder == nil {
              Text("The conversion tools are missing from this copy of the app.").foregroundStyle(.red)
            }
          }.padding(4)
        } label: { Label("2. Output", systemImage: "folder") }

        RunBox(
          run: model.run, canStart: model.canStart,
          hint: model.run.isRunning || model.run.message != nil ? nil : model.problem, start: { model.start() })
      }
      .padding(20)
    }
  }
}
