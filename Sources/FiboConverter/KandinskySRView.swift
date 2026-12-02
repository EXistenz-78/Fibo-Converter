import FiboCore
import SwiftUI

@MainActor @Observable
final class KandinskySRModel {
  var sourceFolder: URL? {
    didSet { rescan(); UserDefaults.standard.set(sourceFolder?.path, forKey: "kandinskySRSourceFolder") }
  }
  var precision: Precision = .eightBitS
  var licenseAccepted = false
  private(set) var located = [RequiredFile: URL]()
  let run = RunController()
  var settings: Settings { Settings.shared }

  init() {
    sourceFolder =
      UserDefaults.standard.string(forKey: "kandinskySRSourceFolder").map { URL(fileURLWithPath: $0) }
      ?? FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
    rescan()
  }

  func rescan() {
    located = sourceFolder.map { FiboSources.locate([KandinskySRConversion.source], in: $0) } ?? [:]
  }

  var modelFile: URL? { located[KandinskySRConversion.source] }
  var vaeMissing: Bool {
    guard let models = settings.modelsFolder else { return false }
    return !FileManager.default.fileExists(atPath: models.appendingPathComponent(KandinskySRConversion.vae).path)
  }
  /// Rough peak disk use on the models volume: the f16 model, plus the 8-bit S copy made from it.
  var neededBytes: Int64 { 8_000_000_000 + (precision.makesI8x ? 4_100_000_000 : 0) }
  var canStart: Bool {
    licenseAccepted && modelFile != nil && settings.modelsFolder != nil && Settings.helpersFolder != nil
      && !run.isRunning && (settings.freeBytes.map { $0 > neededBytes } ?? true)
  }

  func start() {
    guard canStart, let models = settings.modelsFolder, let helpers = Settings.helpersFolder, let modelFile
    else { return }
    let work = models.appendingPathComponent("_kandinsky-sr-work")
    let job = KandinskySRJob(
      modelFile: modelFile, models: models, work: work, helpers: helpers, precision: precision)
    run.start(
      reason: "Converting Kandinsky ImageSR", work: work, steps: KandinskySRConversion.steps(job),
      success: "Done. Refresh the models list in your app. It runs only on the Draw Things engine fork's server.",
      finish: { [weak self] in self?.rescan() })
  }
}

struct KandinskySRView: View {
  @State private var model = KandinskySRModel()
  var settings = Settings.shared

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        GroupBox {
          VStack(alignment: .leading, spacing: 8) {
            Text(
              "Kandinsky ImageSR 2.0 is released by Kandinsky Lab under the MIT licence: free use, commercial included, keeping the copyright notice. Its VAE (FLUX) is Apache 2.0. This app contains and downloads no model weights: you download the file yourself from Hugging Face."
            )
            .fixedSize(horizontal: false, vertical: true)
            HStack {
              Link("Model page", destination: KandinskySRConversion.repositoryURL)
              Link("Licence text", destination: KandinskySRConversion.licenseURL)
            }
            Toggle("I have read the licence.", isOn: $model.licenseAccepted)
          }.padding(4)
        } label: { Label("Licence", systemImage: "doc.text") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            Text(
              "Download this file with your browser (about 8 GB). Save it anywhere in the folder below: the app finds it by name and size."
            )
            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
              Image(systemName: model.modelFile != nil ? "checkmark.circle.fill" : "arrow.down.circle")
                .foregroundStyle(model.modelFile != nil ? Color.green : Color.secondary)
              VStack(alignment: .leading) {
                Text(KandinskySRConversion.source.name).font(.body.monospaced())
                Text(
                  "\(KandinskySRConversion.source.repository) · \(KandinskySRConversion.source.folder) · \(byteString(KandinskySRConversion.source.size))"
                )
                .font(.caption).foregroundStyle(.secondary)
              }
              Spacer()
              Button("Download") { NSWorkspace.shared.open(KandinskySRConversion.source.url) }
            }
            Divider()
            PathRow(
              title: "Folder with the downloaded file", url: model.sourceFolder,
              choose: { chooseFolder(model.sourceFolder) { model.sourceFolder = $0 } },
              extra: ("Check again", { model.rescan() }))
            if model.modelFile == nil {
              Text("File still missing or not fully downloaded (the size must match exactly).")
                .font(.caption).foregroundStyle(.orange)
            }
          }.padding(4)
        } label: { Label("1. Download", systemImage: "arrow.down.doc") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            ModelsFolderRow(needed: model.neededBytes)
            if model.vaeMissing {
              Text(
                "\(KandinskySRConversion.vae) is not in that folder: the model needs it. Download a FLUX.1 or Z-Image model in your app to get it."
              )
              .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            }
            Picker("Result", selection: $model.precision) {
              Text("8-bit S (i8x): about 4 GB, recommended").tag(Precision.eightBitS)
              Text("Full precision (f16): about 8 GB").tag(Precision.full)
              Text("Both").tag(Precision.both)
            }
            .pickerStyle(.radioGroup)
            Text("Kandinsky ImageSR runs only on the Draw Things engine fork's server. It upscales a start image in one step, with no prompt.")
              .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if Settings.helpersFolder == nil {
              Text("The conversion tools are missing from this copy of the app.").foregroundStyle(.red)
            }
          }.padding(4)
        } label: { Label("2. Output", systemImage: "folder") }

        RunBox(
          run: model.run, canStart: model.canStart,
          hint: model.licenseAccepted ? nil : "Accept the licence first.", start: { model.start() })
      }
      .padding(20)
    }
  }
}
