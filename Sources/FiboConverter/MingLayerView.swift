import FiboCore
import SwiftUI

@MainActor @Observable
final class MingLayerModel {
  var version = MingVersion.v01 { didSet { rescan() } }
  var sourceFolder: URL? {
    didSet { rescan(); UserDefaults.standard.set(sourceFolder?.path, forKey: "mingLayerSourceFolder") }
  }
  var precision: Precision = .eightBitS
  var licenseAccepted = false
  private(set) var located = [RequiredFile: URL]()
  private(set) var missingDesign = [String]()
  private(set) var needs = MingShared.Needs(encoder: false, vae: false)
  let run = RunController()
  var settings: Settings { Settings.shared }

  init() {
    sourceFolder =
      UserDefaults.standard.string(forKey: "mingLayerSourceFolder").map { URL(fileURLWithPath: $0) }
      ?? UserDefaults.standard.string(forKey: "mingSourceFolder").map { URL(fileURLWithPath: $0) }
      ?? FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
    rescan()
  }

  func rescan() {
    needs = settings.modelsFolder.map { MingShared.needs(in: $0) } ?? MingShared.Needs(encoder: true, vae: true)
    located = sourceFolder.map { FiboSources.locate(files, in: $0) } ?? [:]
    missingDesign = settings.modelsFolder.map { MingLayerConversion.missingDesignFiles(in: $0) } ?? []
  }

  var files: [RequiredFile] {
    MingLayerSources.files(version) + (version == .v02 && needs.vae ? [MingSources.vae] : [])
  }
  var allFilesFound: Bool { files.allSatisfy { located[$0] != nil } }
  /// Rough peak disk use on the models volume: the Layer parts of the text encoder (2.7 GB in full precision, 1.4 GB
  /// at 8-bit S), the text encoder's own file (1.4 GB; its 18 GB of tensor data is a clone on APFS) and the model
  /// (12 GB, plus 6 GB for 8-bit S).
  var neededBytes: Int64 {
    let own = 2_700_000_000 + 2_800_000_000 + 12_400_000_000 + (precision.makesI8x ? 6_200_000_000 : 0) as Int64
    return version == .v02 && needs.encoder ? max(55_000_000_000, own + 20_000_000_000) : own
  }
  var canStart: Bool {
    licenseAccepted && allFilesFound && (version == .v02 || missingDesign.isEmpty) && settings.modelsFolder != nil
      && Settings.helpersFolder != nil && !run.isRunning && (settings.freeBytes.map { $0 > neededBytes } ?? true)
  }

  func start() {
    guard canStart, let models = settings.modelsFolder, let helpers = Settings.helpersFolder,
      let modelFile = located[files[0]], let encoder = located[files[1]]
    else { return }
    let work = models.appendingPathComponent(version.workFolder("_ming-layer"))
    let job = MingLayerJob(
      modelFile: modelFile, textEncoderFile: encoder, models: models, work: work, helpers: helpers,
      precision: precision, version: version,
      shared: version == .v02 ? MingSharedSources(encoderFile: nil, vaeFile: located[MingSources.vae]) : nil)
    run.start(
      reason: "Converting Ming-Image \(version.rawValue) Design-Layer", work: work, steps: MingLayerConversion.steps(job),
      success:
        "Done. Refresh the models list in your app. Use the fork's server (DT Hub 1.10.0 and later): the design as the start image, batch size = layers + 1, guidance 3, 12 steps.",
      finish: { [weak self] in self?.rescan() })
  }
}

struct MingLayerView: View {
  @State private var model = MingLayerModel()
  var settings = Settings.shared

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        Picker("Release", selection: $model.version) {
          ForEach(MingVersion.allCases) { Text("Ming-Image \($0.rawValue)").tag($0) }
        }
        .pickerStyle(.segmented).disabled(model.run.isRunning)

        GroupBox {
          VStack(alignment: .leading, spacing: 8) {
            Text(
              "Ming-Image \(model.version.rawValue) Design-Layer is released by inclusionAI under the MIT licence: free use, commercial included, keeping the copyright notice. It splits a finished design into transparent layers. This app contains and downloads no model weights: you download the ComfyUI files yourself from Hugging Face (Comfy-Org/Ming-Image)."
            )
            .fixedSize(horizontal: false, vertical: true)
            HStack {
              Link("Model page", destination: MingLayerSources.repositoryURL(model.version))
              Link("Licence text", destination: MingLayerSources.licenseURL)
            }
            Toggle("I have read the licence.", isOn: $model.licenseAccepted)
          }.padding(4)
        } label: { Label("Licence", systemImage: "doc.text") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            Text(
              model.version == .v01
                ? "Download these two files with your browser (about 49 GB). Save them anywhere in the folder below: the app finds them by name and size. Ming-Image 0.1 Design must already be converted (tab Ming-Image): the Layer model uses its vision tower, VAE and tokenizer, and its text encoder gets only the parts that differ from the Layer file."
                : "Download the files below with your browser (\(byteString(model.files.reduce(0) { $0 + $1.size }))) and save them anywhere in the folder below. No other Ming model need be converted: the shared files that are missing are built from these."
            )
            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ForEach(model.files) { file in
              HStack {
                Image(systemName: model.located[file] != nil ? "checkmark.circle.fill" : "arrow.down.circle")
                  .foregroundStyle(model.located[file] != nil ? Color.green : Color.secondary)
                VStack(alignment: .leading) {
                  Text(file.name).font(.body.monospaced())
                  Text("\(file.repository) · \(file.folder) · \(byteString(file.size))").font(.caption)
                    .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Download") { NSWorkspace.shared.open(file.url) }
              }
            }
            Divider()
            PathRow(
              title: "Folder with the downloaded files", url: model.sourceFolder,
              choose: { chooseFolder(model.sourceFolder) { model.sourceFolder = $0 } },
              extra: ("Check again", { model.rescan() }))
            if !model.allFilesFound {
              Text("Files still missing or not fully downloaded (the size must match exactly).")
                .font(.caption).foregroundStyle(.orange)
            }
          }.padding(4)
        } label: { Label("1. Download", systemImage: "arrow.down.doc") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            ModelsFolderRow(needed: model.neededBytes)
            if model.version == .v01 && !model.missingDesign.isEmpty {
              Text(
                "Convert Ming-Image Design first (tab Ming-Image). Missing in the models folder: \(model.missingDesign.joined(separator: ", "))."
              )
              .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            }
            Picker("Result", selection: $model.precision) {
              Text(model.version == .v02 && model.needs.encoder ? "8-bit S (i8x): about 28 GB in all, recommended" : "8-bit S (i8x): about 8 GB more, recommended").tag(Precision.eightBitS)
              Text(model.version == .v02 && model.needs.encoder ? "Full precision model (f16): about 34 GB in all" : "Full precision model (f16): about 14 GB more").tag(Precision.full)
              Text("Both").tag(Precision.both)
            }
            .pickerStyle(.radioGroup)
            Text(
              "The text encoder is always 8-bit S. Design-Layer runs only on the Draw Things engine fork (the gRPCServerCLI of DT Hub 1.10.0 and later): the design as the start image (strength 1), a prompt that lists the layers, batch size = layers + 1, 12 steps, guidance 3, 1024 px."
            )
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
    .onAppear { model.rescan() }
  }
}
