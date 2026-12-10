import FiboCore
import SwiftUI

@MainActor @Observable
final class Ideogram46Model {
  var sourceFolder: URL? {
    didSet { rescan(); UserDefaults.standard.set(sourceFolder?.path, forKey: "ideogram46SourceFolder") }
  }
  var precision: Precision = .eightBitS
  var licenseAccepted = false
  private(set) var located = [RequiredFile: URL]()
  let run = RunController()
  var settings: Settings { Settings.shared }

  init() {
    sourceFolder =
      UserDefaults.standard.string(forKey: "ideogram46SourceFolder").map { URL(fileURLWithPath: $0) }
      ?? FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
    rescan()
  }

  func rescan() {
    located = sourceFolder.map { Ideogram46Conversion.locate(in: $0) } ?? [:]
  }

  var shard1: URL? { located[Ideogram46Conversion.shard1] }
  var shard2: URL? { located[Ideogram46Conversion.shard2] }
  var missingDependencies: [String] {
    settings.modelsFolder.map { Ideogram46Conversion.missingDependencies(in: $0) } ?? []
  }
  /// Rough peak disk use on the models volume: the joined file, the f16 model and the 8-bit S copy made from it.
  var neededBytes: Int64 { precision.makesI8x ? 57_000_000_000 : 50_000_000_000 }
  var canStart: Bool {
    licenseAccepted && shard1 != nil && shard2 != nil && settings.modelsFolder != nil
      && Settings.helpersFolder != nil && !run.isRunning && (settings.freeBytes.map { $0 > neededBytes } ?? true)
  }

  func start() {
    guard canStart, let models = settings.modelsFolder, let helpers = Settings.helpersFolder, let shard1, let shard2
    else { return }
    let work = models.appendingPathComponent("_ideogram46-work")
    let job = Ideogram46Job(
      shard1: shard1, shard2: shard2, models: models, work: work, helpers: helpers, precision: precision)
    run.start(
      reason: "Converting Ideogram 4.6", work: work, steps: Ideogram46Conversion.steps(job),
      success: "Done. In DT Hub press Update in the Modelli tab. Use 12 steps, guidance 1, Shift 1, DDIM Trailing.",
      finish: { [weak self] in self?.rescan() })
  }
}

struct Ideogram46View: View {
  @State private var model = Ideogram46Model()
  var settings = Settings.shared

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        GroupBox {
          VStack(alignment: .leading, spacing: 8) {
            Text(
              "Ideogram 4.6 dev is released by Ideogram under its own non-commercial licence. Commercial use is allowed only below US$1,000,000 of yearly revenue and on the licence's conditions: read it before using the model or its images for work. This app contains and downloads no model weights: you download the files yourself from Hugging Face, after accepting the licence there."
            )
            .fixedSize(horizontal: false, vertical: true)
            HStack {
              Link("Model page", destination: Ideogram46Conversion.repositoryURL)
              Link("Licence text", destination: Ideogram46Conversion.licenseURL)
            }
            Toggle("I have read the licence.", isOn: $model.licenseAccepted)
          }.padding(4)
        } label: { Label("Licence", systemImage: "doc.text") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            Text(
              "Download these two files with your browser (about 18.6 GB), signed in to Hugging Face. Save them anywhere in the folder below: the app finds them by name and size, also when the browser adds a number to the name."
            )
            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            row(Ideogram46Conversion.shard1, found: model.shard1)
            row(Ideogram46Conversion.shard2, found: model.shard2)
            Divider()
            PathRow(
              title: "Folder with the downloaded files", url: model.sourceFolder,
              choose: { chooseFolder(model.sourceFolder) { model.sourceFolder = $0 } },
              extra: ("Check again", { model.rescan() }))
            if model.shard1 == nil || model.shard2 == nil {
              Text("Files still missing or not fully downloaded (the size must match exactly).")
                .font(.caption).foregroundStyle(.orange)
            }
          }.padding(4)
        } label: { Label("1. Download", systemImage: "arrow.down.doc") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            ModelsFolderRow(needed: model.neededBytes)
            ForEach(model.missingDependencies, id: \.self) { name in
              Text(
                "\(name) is not in that folder: the model needs it. Download an Ideogram 4 model in your app to get it."
              )
              .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            }
            Picker("Result", selection: $model.precision) {
              Text("8-bit S (i8x): about 9.5 GB, recommended").tag(Precision.eightBitS)
              Text("Full precision (f16): about 18.6 GB").tag(Precision.full)
              Text("Both").tag(Precision.both)
            }
            .pickerStyle(.radioGroup)
            Text("Ideogram 4.6 runs only on the server of DT Hub. It makes images from text and edits them: the canvas and the Moodboard pictures are the references.")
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

  private func row(_ file: RequiredFile, found: URL?) -> some View {
    HStack {
      Image(systemName: found != nil ? "checkmark.circle.fill" : "arrow.down.circle")
        .foregroundStyle(found != nil ? Color.green : Color.secondary)
      VStack(alignment: .leading) {
        Text(file.name).font(.body.monospaced())
        Text("\(file.repository) · \(file.folder) · \(byteString(file.size))")
          .font(.caption).foregroundStyle(.secondary)
      }
      Spacer()
      Button("Download") { NSWorkspace.shared.open(file.url) }
    }
  }
}
