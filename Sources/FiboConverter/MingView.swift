import FiboCore
import SwiftUI

@MainActor @Observable
final class MingModel {
  var version = MingVersion.v01 { didSet { rescan() } }
  var sourceFolder: URL? { didSet { rescan(); UserDefaults.standard.set(sourceFolder?.path, forKey: "mingSourceFolder") } }
  var precision: Precision = .eightBitS
  var licenseAccepted = false
  private(set) var located = [RequiredFile: URL]()
  private(set) var needs = MingShared.Needs(encoder: false, vae: false)
  let run = RunController()
  var settings: Settings { Settings.shared }

  init() {
    sourceFolder =
      UserDefaults.standard.string(forKey: "mingSourceFolder").map { URL(fileURLWithPath: $0) }
      ?? FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
    rescan()
  }

  func rescan() {
    needs =
      settings.modelsFolder.map { MingShared.needs(in: $0) } ?? MingShared.Needs(encoder: true, vae: true)
    located = sourceFolder.map { FiboSources.locate(files, in: $0) } ?? [:]
  }

  /// 0.2 also asks for what builds the shared files, when they are not in the models folder yet.
  var files: [RequiredFile] {
    guard version == .v02 else { return MingSources.all }
    return Ming02DesignSources.all + (needs.encoder ? [MingSources.textEncoder] : [])
      + (needs.vae ? [MingSources.vae] : [])
  }
  var allFilesFound: Bool { files.allSatisfy { located[$0] != nil } }
  /// Rough peak disk use on the models volume: the text encoder in full precision (35 GB) next to its 8-bit S
  /// copy (18 GB), then the model (12 GB, plus 6 GB for 8-bit S), the vision tower and the VAE.
  var neededBytes: Int64 {
    // 0.2 builds on 0.1's files: the gathered parts (3.1 GB), their converted copies (4.1 GB) and the model.
    if version == .v02 {
      // Building the shared files peaks at 55 GB (the full-precision text encoder next to its 8-bit S copy).
      let own = 3_100_000_000 + 4_100_000_000 + 12_400_000_000 + (precision.makesI8x ? 6_200_000_000 : 0) as Int64
      return needs.encoder ? max(55_000_000_000, own + 20_000_000_000) : own
    }
    var total: Int64 = 35_000_000_000 + 17_800_000_000 + 1_500_000_000 + 300_000_000
    total = max(total, 17_800_000_000 + 1_800_000_000 + 12_400_000_000 + (precision.makesI8x ? 6_200_000_000 : 0))
    return total
  }
  var canStart: Bool {
    licenseAccepted && allFilesFound && settings.modelsFolder != nil && Settings.helpersFolder != nil
      && !run.isRunning && (settings.freeBytes.map { $0 > neededBytes } ?? true)
  }

  func start() {
    guard canStart, let models = settings.modelsFolder, let helpers = Settings.helpersFolder else { return }
    let work = models.appendingPathComponent(version.workFolder("_ming"))
    let steps: [WorkStep]
    switch version {
    case .v01:
      guard let modelFile = located[MingSources.model], let encoder = located[MingSources.textEncoder],
        let vae = located[MingSources.vae]
      else { return }
      steps = MingConversion.steps(
        MingJob(
          modelFile: modelFile, textEncoderFile: encoder, vaeFile: vae, models: models, work: work,
          helpers: helpers, precision: precision))
    case .v02:
      let encoder = Ming02DesignSources.encoderFiles.compactMap { located[$0] }
      guard let modelFile = located[Ming02DesignSources.model], encoder.count == 3 else { return }
      steps = Ming02DesignConversion.steps(
        Ming02DesignJob(
          modelFile: modelFile, encoderFiles: encoder, models: models, work: work, helpers: helpers,
          precision: precision,
          shared: MingSharedSources(
            encoderFile: located[MingSources.textEncoder], vaeFile: located[MingSources.vae])))
    }
    run.start(
      reason: "Converting Ming-Image \(version.rawValue)", work: work, steps: steps,
      success: "Done. Refresh the models list in your app. Use the fork's server (DT Hub 1.8.3 and later), 12 steps, no guidance.",
      finish: { [weak self] in self?.rescan() })
  }
}

struct MingView: View {
  @State private var model = MingModel()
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
              "Ming-Image \(model.version.rawValue) Design is released by inclusionAI under the MIT licence: free use, commercial included, keeping the copyright notice. This app contains and downloads no model weights: you download the ComfyUI files yourself from Hugging Face (Comfy-Org/Ming-Image)."
            )
            .fixedSize(horizontal: false, vertical: true)
            HStack {
              Link("Model page", destination: model.version == .v01 ? MingSources.repositoryURL : Ming02DesignSources.repositoryURL)
              Link("Licence text", destination: MingSources.licenseURL)
            }
            Toggle("I have read the licence.", isOn: $model.licenseAccepted)
          }.padding(4)
        } label: { Label("Licence", systemImage: "doc.text") }

        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            Text(
              model.version == .v01
                ? "Download these three files with your browser (about 49 GB). Save them anywhere in the folder below: the app finds them by name and size."
                : "Download the files below with your browser (\(byteString(model.files.reduce(0) { $0 + $1.size }))) and save them anywhere in the folder below. 0.1 need not be converted: when its shared files (language model, vision tower, tokenizer, VAE) are not in the models folder, the list also asks for what builds them."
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
            Picker("Result", selection: $model.precision) {
              Text(model.version == .v01 ? "8-bit S (i8x): about 26 GB in all, recommended" : (model.needs.encoder ? "8-bit S (i8x): about 28 GB in all, recommended" : "8-bit S (i8x): about 8 GB more, recommended")).tag(Precision.eightBitS)
              Text(model.version == .v01 ? "Full precision model (f16): about 32 GB in all" : (model.needs.encoder ? "Full precision model (f16): about 34 GB in all" : "Full precision model (f16): about 14 GB more")).tag(Precision.full)
              Text("Both").tag(Precision.both)
            }
            .pickerStyle(.radioGroup)
            Text(
              "The text encoder is always quantized to 8-bit S (the engine uses that copy); the vision tower (for editing) and the VAE stay in full precision. Ming-Image runs only on the Draw Things engine fork (the gRPCServerCLI of DT Hub 1.8.3 and later includes it): 12 steps, no guidance, 1024 or 2048 px. Z-Image LoRAs work on it."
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
