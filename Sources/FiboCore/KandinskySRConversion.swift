import Foundation

public struct KandinskySRJob: Sendable {
  public var modelFile: URL
  public var models: URL
  public var work: URL
  public var helpers: URL
  public var precision: Precision

  public init(modelFile: URL, models: URL, work: URL, helpers: URL, precision: Precision) {
    self.modelFile = modelFile
    self.models = models
    self.work = work
    self.helpers = helpers
    self.precision = precision
  }
}

/// Kandinsky ImageSR 2.0 (Kandinsky Lab, MIT): one-step image super-resolution. Only the transformer is converted; it
/// has no text encoder, and its VAE is the FLUX one Draw Things already uses.
public enum KandinskySRConversion {
  public static let repositoryURL = URL(string: "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0")!
  public static let licenseURL = URL(string: "https://opensource.org/license/mit")!
  public static let source = RequiredFile(
    repository: "kandinskylab/Kandinsky-ImageSR-2.0",
    path: "transformer/diffusion_pytorch_model.safetensors", size: 7_929_931_224)

  public static let modelBase = "kandinsky_image_sr_2_0"
  public static func model(_ suffix: String) -> String { "\(modelBase)_\(suffix).ckpt" }
  public static let vae = "flux_1_vae_f16.ckpt"

  /// The same values as the engine fork's own `ModelZoo` entries for these files: an entry here replaces the built-in
  /// one of the same file, so no modifier. `prefix` and `upcast_attention` are required: without them the engine drops
  /// the whole entry silently.
  public static func customJSONEntry(file: String) -> [String: Any] {
    [
      "name": file == model("i8x") ? "Kandinsky ImageSR 2.0 (8-bit S)" : "Kandinsky ImageSR 2.0",
      "file": file, "version": "kandinsky_sr", "autoencoder": vae,
      "default_scale": 16, "prefix": "", "upcast_attention": false,
      "objective": ["u": ["condition_scale": 1000]],
      "noise_discretization": ["rf": ["_0": ["sigma_min": 0, "sigma_max": 1, "condition_scale": 1000]]],
      "note": "Kandinsky ImageSR 2.0 by Kandinsky Lab (MIT; FLUX VAE: Apache 2.0): one-step super-resolution, no prompt.",
    ]
  }

  public static func steps(_ job: KandinskySRJob) -> [WorkStep] {
    let converter = job.helpers.appendingPathComponent("ModelConverter")
    let quantizer = job.helpers.appendingPathComponent("QuantI8x")
    let modelF16 = job.models.appendingPathComponent(model("f16"))
    // Converted in the work folder: an f16 model already in the models folder is only replaced when f16 is asked for.
    let madeF16 = job.work.appendingPathComponent(model("f16"))
    let modelI8x = job.models.appendingPathComponent(model("i8x"))
    var steps = [WorkStep]()

    steps.append(
      WorkStep("model", "Convert the model") { context in
        try Pipeline.removeModelFile(madeF16)
        try await context.exec(
          converter, ["--kandinsky-sr", "-f", job.modelFile.path, "-n", modelBase, "-o", job.work.path])
        guard FileManager.default.fileExists(atPath: madeF16.path) else {
          throw FiboError.message("The converter did not write \(modelF16.lastPathComponent).")
        }
      })
    if job.precision.makesI8x {
      steps.append(
        WorkStep("quantize", "Quantize the model to 8-bit S") { context in
          try Pipeline.removeModelFile(modelI8x)
          // A resumed run may have moved it to the models folder already.
          let source = FileManager.default.fileExists(atPath: madeF16.path) ? madeF16 : modelF16
          try await context.exec(quantizer, ["-i", source.path, "-m", "kandinsky_sr", "-o", modelI8x.path])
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
