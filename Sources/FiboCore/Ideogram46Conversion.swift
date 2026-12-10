import Foundation

public struct Ideogram46Job: Sendable {
  public var shard1: URL
  public var shard2: URL
  public var models: URL
  public var work: URL
  public var helpers: URL
  public var precision: Precision

  public init(shard1: URL, shard2: URL, models: URL, work: URL, helpers: URL, precision: Precision) {
    self.shard1 = shard1
    self.shard2 = shard2
    self.models = models
    self.work = work
    self.helpers = helpers
    self.precision = precision
  }
}

/// Ideogram 4.6 dev (Ideogram, non-commercial licence with conditions): text to image. Only the transformer is
/// converted; its text encoder and VAE are the ones Draw Things already downloads for Ideogram 4.
public enum Ideogram46Conversion {
  public static let repositoryURL = URL(string: "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev")!
  public static let licenseURL = URL(
    string:
      "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"
  )!
  private static let repository = "ideogram-ai/Ideogram-4.6-dev"
  public static let shard1 = RequiredFile(
    repository: repository, path: "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    size: 9_968_337_928)
  public static let shard2 = RequiredFile(
    repository: repository, path: "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    size: 8_595_041_952)

  public static let modelBase = "ideogram_4_6_dev"
  public static func model(_ suffix: String) -> String { "\(modelBase)_\(suffix).ckpt" }
  public static let textEncoder = "qwen_3_vl_8b_instruct_q8p.ckpt"
  public static let vae = "flux_2_vae_f16.ckpt"

  /// Fibo's transformer files have the same names, so a browser saves these as "name (1)" or "name-1": any such
  /// name is accepted, and the exact size says which file it is.
  public static func locate(in folder: URL) -> [RequiredFile: URL] {
    var found = [RequiredFile: URL]()
    let patterns = [shard1, shard2].map { file in
      let stem = NSRegularExpression.escapedPattern(for: (file.name as NSString).deletingPathExtension)
      return (file: file, pattern: "^\(stem)( \\([0-9]+\\)|-[0-9]+)?\\.safetensors$")
    }
    guard
      let enumerator = FileManager.default.enumerator(
        at: folder, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
        options: [.skipsHiddenFiles, .skipsPackageDescendants])
    else { return found }
    for case let url as URL in enumerator {
      if enumerator.level > 3 { enumerator.skipDescendants() }
      for (file, pattern) in patterns where found[file] == nil {
        guard url.lastPathComponent.range(of: pattern, options: .regularExpression) != nil,
          let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
          values.isRegularFile == true, Int64(values.fileSize ?? -1) == file.size
        else { continue }
        found[file] = url
      }
    }
    return found
  }

  public static func missingDependencies(in models: URL) -> [String] {
    [textEncoder, vae].filter { !FileManager.default.fileExists(atPath: models.appendingPathComponent($0).path) }
  }

  /// `prefix` and `upcast_attention` are required: without them the engine drops the whole entry silently.
  public static func customJSONEntry(file: String) -> [String: Any] {
    [
      "name": file == model("i8x") ? "Ideogram 4.6 dev (8-bit S)" : "Ideogram 4.6 dev",
      "file": file, "version": "ideogram_4", "text_encoder": textEncoder, "autoencoder": vae,
      "default_scale": 16, "prefix": "", "upcast_attention": false,
      "objective": ["u": ["condition_scale": 1000]],
      "noise_discretization": ["rf": ["_0": ["sigma_min": 0, "sigma_max": 1, "condition_scale": 1000]]],
      "note":
        "Ideogram 4.6 dev by Ideogram (non-commercial licence; commercial use only under US$1M yearly revenue). Use 12 steps, guidance 1, Shift 1, sampler DDIM Trailing.",
    ]
  }

  public static func steps(_ job: Ideogram46Job) -> [WorkStep] {
    let converter = job.helpers.appendingPathComponent("ModelConverter")
    let quantizer = job.helpers.appendingPathComponent("QuantI8x")
    let merged = job.work.appendingPathComponent("ideogram_4_6_merged.safetensors")
    let modelF16 = job.models.appendingPathComponent(model("f16"))
    // Converted in the work folder: an f16 model already in the models folder is only replaced when f16 is asked for.
    let madeF16 = job.work.appendingPathComponent(model("f16"))
    let modelI8x = job.models.appendingPathComponent(model("i8x"))
    var steps = [WorkStep]()

    steps.append(
      WorkStep("merge", "Join the two transformer files") { context in
        try Safetensors.merge(
          [job.shard1, job.shard2], to: merged, isCancelled: { context.isCancelled },
          progress: { written, total in context.progress(Double(written) / Double(total)) })
      })
    steps.append(
      WorkStep("model", "Convert the model") { context in
        // Always from a new file: the converter folds the reference weights into it only once.
        try Pipeline.removeModelFile(madeF16)
        try await context.exec(
          converter, ["--ideogram-4-6", "-f", merged.path, "-n", modelBase, "-o", job.work.path])
        guard FileManager.default.fileExists(atPath: madeF16.path) else {
          throw FiboError.message("The converter did not write \(modelF16.lastPathComponent).")
        }
        try FileManager.default.removeItem(at: merged)
      })
    if job.precision.makesI8x {
      steps.append(
        WorkStep("quantize", "Quantize the model to 8-bit S") { context in
          try Pipeline.removeModelFile(modelI8x)
          // A resumed run may have moved it to the models folder already.
          let source = FileManager.default.fileExists(atPath: madeF16.path) ? madeF16 : modelF16
          try await context.exec(quantizer, ["-i", source.path, "-m", "ideogram_4", "-o", modelI8x.path])
          guard FileManager.default.fileExists(atPath: modelI8x.path) else {
            throw FiboError.message("The quantizer did not write \(modelI8x.lastPathComponent).")
          }
        })
    }
    if job.precision.keepsF16 {
      steps.append(
        WorkStep("place", "Put the full-precision model in the models folder", alwaysRun: true) { _ in
          let manager = FileManager.default
          // The data first: the .ckpt is what the apps list. What an interrupted run already moved stays.
          for suffix in ["-tensordata", ""] {
            let made = URL(fileURLWithPath: madeF16.path + suffix)
            let target = URL(fileURLWithPath: modelF16.path + suffix)
            guard manager.fileExists(atPath: made.path) else { continue }
            if manager.fileExists(atPath: target.path) { try manager.removeItem(at: target) }
            try manager.moveItem(at: made, to: target)
          }
          guard manager.fileExists(atPath: modelF16.path) else {
            throw FiboError.message("\(modelF16.lastPathComponent) is missing.")
          }
        })
    }
    steps.append(
      WorkStep("register", "Add to the library (custom.json)", alwaysRun: true) { context in
        var entries = [[String: Any]]()
        if job.precision.keepsF16 { entries.append(customJSONEntry(file: model("f16"))) }
        if job.precision.makesI8x { entries.append(customJSONEntry(file: model("i8x"))) }
        if let backup = try CustomJSON.register(entries, in: job.models) {
          context.log("Backup of custom.json: \(backup.lastPathComponent)")
        }
      })
    return steps
  }
}
