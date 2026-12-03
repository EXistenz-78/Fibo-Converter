import FiboCore
import SwiftUI

@MainActor @Observable
final class QuantizeModel {
  private(set) var rows = [QuantRow]()
  private(set) var isListing = false
  private(set) var listError: String?
  var formats = [String: QuantFormat]()
  /// A quantization waiting for the user to agree to replace its output.
  var replacing: QuantizeJob?
  let run = RunController()
  var settings: Settings { Settings.shared }

  func refresh() {
    guard !isListing, !run.isRunning else { return }
    rows = []
    listError = nil
    guard let models = settings.modelsFolder, let helpers = Settings.helpersFolder else { return }
    isListing = true
    Task {
      do {
        let listing = try await Quantization.list(models: models, helpers: helpers)
        let url = models.appendingPathComponent("custom.json")
        let custom = FileManager.default.fileExists(atPath: url.path) ? try Data(contentsOf: url) : nil
        rows = try Quantization.rows(listing: listing, customJSON: custom, folder: models)
      } catch {
        listError = error.localizedDescription
      }
      isListing = false
      // The folder may have been changed while this one was being read.
      if settings.modelsFolder != models { refresh() }
    }
  }

  func quantize(_ row: QuantRow) {
    guard !run.isRunning, let models = settings.modelsFolder, let helpers = Settings.helpersFolder
    else { return }
    let job = QuantizeJob(
      row: row, format: formats[row.file] ?? .i8x, models: models,
      work: models.appendingPathComponent("_quantize-work"), helpers: helpers)
    if FileManager.default.fileExists(atPath: job.output.path) {
      replacing = job
    } else {
      start(job)
    }
  }

  func start(_ job: QuantizeJob) {
    run.start(
      reason: "Quantizing \(job.row.file)", work: job.work, steps: Quantization.steps(job),
      success: "Done: \(job.outputName). Refresh the models list in your app.",
      finish: { [weak self] in self?.refresh() })
  }
}

struct QuantizeView: View {
  @State private var model = QuantizeModel()
  var settings = Settings.shared

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        GroupBox {
          VStack(alignment: .leading, spacing: 10) {
            PathRow(
              title: "Models folder (your Draw Things / Atelier / DT Hub folder)", url: settings.modelsFolder,
              choose: { chooseFolder(settings.modelsFolder) { settings.modelsFolder = $0 } },
              extra: ("Refresh", { model.refresh() }))
            Text(
              "Models that are not quantized yet are highlighted. The original is never changed: the result is a new file with its own entry in custom.json. Combinations marked experimental have not been tried: compare their pictures with the original before relying on them."
            )
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if Settings.helpersFolder == nil {
              Text("The conversion tools are missing from this copy of the app.").foregroundStyle(.red)
            }
          }.padding(4)
        } label: { Label("Folder", systemImage: "folder") }

        GroupBox {
          VStack(alignment: .leading, spacing: 6) {
            if model.isListing { ProgressView("Reading the models…").controlSize(.small) }
            if let error = model.listError {
              Text(error).foregroundStyle(.red).textSelection(.enabled)
            }
            if !model.isListing && model.listError == nil && model.rows.isEmpty {
              Text("No models found in that folder.").foregroundStyle(.secondary)
            }
            ForEach(model.rows) { row in modelRow(row) }
          }
          .frame(maxWidth: .infinity, alignment: .leading).padding(4)
        } label: { Label("Models", systemImage: "square.stack.3d.up") }

        if !model.run.rows.isEmpty {
          RunBox(run: model.run, canStart: false, showsStart: false, start: {})
        }
      }
      .padding(20)
    }
    .onAppear { model.refresh() }
    .onChange(of: settings.modelsFolder) { model.refresh() }
    .alert(
      "Replace \(model.replacing?.outputName ?? "")?",
      isPresented: Binding(get: { model.replacing != nil }, set: { if !$0 { model.replacing = nil } })
    ) {
      Button("Replace", role: .destructive) {
        if var job = model.replacing {
          job.overwrite = true
          model.start(job)
        }
      }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text("A file with that name is already in the models folder.")
    }
  }

  private func modelRow(_ row: QuantRow) -> some View {
    HStack {
      VStack(alignment: .leading) {
        Text(row.name)
        Text("\(row.file) · \(row.version) · \(byteString(row.bytes))")
          .font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
      }
      Spacer()
      switch row.status {
      case .unquantized:
        Picker(
          "Format",
          selection: Binding(get: { model.formats[row.file] ?? .i8x }, set: { model.formats[row.file] = $0 })
        ) {
          ForEach(row.formats, id: \.self) { format in
            Text(
              format.rawValue
                + (Quantization.isVerified(version: row.version, format: format) ? "" : " (experimental)")
            ).tag(format)
          }
        }
        .labelsHidden().frame(width: 170)
        Button("Quantize") { model.quantize(row) }.disabled(model.run.isRunning)
      case .quantized(let codecs):
        Text("Quantized (\(codecs.joined(separator: ", ")))").font(.caption).foregroundStyle(.secondary)
      case .unsupported(let reason):
        Text(reason).font(.caption).foregroundStyle(.secondary)
      case .missing:
        Text("File missing").font(.caption).foregroundStyle(.orange)
      }
    }
    .padding(6)
    .background(row.status == .unquantized ? Color.accentColor.opacity(0.12) : Color.clear)
    .clipShape(RoundedRectangle(cornerRadius: 6))
  }
}
