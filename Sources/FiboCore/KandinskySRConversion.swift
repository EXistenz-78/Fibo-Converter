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

  /// The same values as the engine fork's own `ModelZoo` entries for these files.
  public static func customJSONEntry(file: String) -> [String: Any] {
    [
      "name": file == model("i8x") ? "Kandinsky ImageSR 2.0 (8-bit S)" : "Kandinsky ImageSR 2.0",
      "file": file, "version": "kandinsky_sr", "modifier": "inpainting", "autoencoder": vae,
      "default_scale": 16, "prefix": "",
      "objective": ["u": ["condition_scale": 1000]],
      "noise_discretization": ["rf": ["_0": ["sigma_min": 0, "sigma_max": 1, "condition_scale": 1000]]],
      "note": "Kandinsky ImageSR 2.0 by Kandinsky Lab (MIT; FLUX VAE: Apache 2.0): one-step super-resolution, no prompt.",
    ]
  }

  public static func steps(_ job: KandinskySRJob) -> [WorkStep] {
    let converter = job.helpers.appendingPathComponent("ModelConverter")
    let quantizer = job.helpers.appendingPathComponent("QuantI8x")
    let modelF16 = job.models.appendingPathComponent(model("f16"))
    let modelI8x = job.models.appendingPathComponent(model("i8x"))
    var steps = [WorkStep]()

    steps.append(
      WorkStep("model", "Convert the model") { context in
        try Pipeline.removeModelFile(modelF16)
        try await context.exec(
          converter, ["--kandinsky-sr", "-f", job.modelFile.path, "-n", modelBase, "-o", job.models.path])
        guard FileManager.default.fileExists(atPath: modelF16.path) else {
          throw FiboError.message("The converter did not write \(modelF16.lastPathComponent).")
        }
      })
    if job.precision.makesI8x {
      steps.append(
        WorkStep("quantize", "Quantize the model to 8-bit S") { context in
          try Pipeline.removeModelFile(modelI8x)
          try await context.exec(quantizer, ["-i", modelF16.path, "-m", "kandinsky_sr", "-o", modelI8x.path])
          guard FileManager.default.fileExists(atPath: modelI8x.path) else {
            throw FiboError.message("The quantizer did not write \(modelI8x.lastPathComponent).")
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
    steps.append(
      WorkStep("cleanup", "Remove temporary files", alwaysRun: true) { _ in
        if !job.precision.keepsF16 {
          // Only an input of the quantizer: the Trash keeps it recoverable.
          for url in [modelF16, URL(fileURLWithPath: modelF16.path + "-tensordata")]
          where FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.trashItem(at: url, resultingItemURL: nil)
          }
        }
      })
    return steps
  }
}
