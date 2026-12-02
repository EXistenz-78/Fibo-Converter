import Foundation

/// The VAE families that can be converted on their own.
public enum VAEFamily: String, CaseIterable, Identifiable, Sendable {
  case h3Image, qwenImage21, flux2, qwenImage

  public var id: String { rawValue }
  public var title: String {
    switch self {
    case .h3Image: return "MiniMax H3 Image"
    case .qwenImage21: return "Qwen Image 2.1"
    case .flux2: return "FLUX.2 / MOSS Image"
    case .qwenImage: return "Krea 2 / Qwen Image"
    }
  }
  /// The option of `ModelConverter`.
  public var flag: String {
    switch self {
    case .h3Image: return "--h3-image-vae"
    case .qwenImage21: return "--qwen-image-2-1-vae"
    case .flux2: return "--flux-2-vae"
    case .qwenImage: return "--qwen-image-vae"
    }
  }

  /// Whether a safetensors header is a VAE of this family, by the names (and a shape) only it has.
  func matches(_ header: SafetensorsHeader) -> Bool {
    let shapes = Dictionary(header.entries.map { ($0.name, $0.shape) }, uniquingKeysWith: { first, _ in first })
    switch self {
    case .h3Image:
      return shapes["decoder.register_tokens"] != nil && shapes["encoder.down.0.block.0.norm1.weight"] != nil
    case .qwenImage21:
      return shapes["decoder.upsamples.0.upsamples.0.residual.2.weight"] != nil
        && shapes["conv2.weight"] == [64, 64, 1, 1, 1]
    case .flux2:
      // 32 latent channels, with diffusers' names or Black Forest Labs'.
      return shapes["decoder.conv_in.weight"] == [512, 32, 3, 3]
        && (shapes["decoder.mid_block.resnets.0.norm1.weight"] != nil || shapes["decoder.mid.block_1.norm1.weight"] != nil)
    case .qwenImage:
      // Wan 2.1's names with 16 latent channels and RGB in (Ming-Image's has RGBA).
      return shapes["decoder.upsamples.0.residual.2.weight"] != nil && shapes["conv2.weight"] == [16, 16, 1, 1, 1]
        && shapes["encoder.conv1.weight"] == [96, 3, 3, 3, 3]
    }
  }
}

public struct VAEJob: Sendable {
  public var input: URL
  public var name: String
  public var family: VAEFamily
  public var models: URL
  public var work: URL
  public var helpers: URL

  public init(input: URL, name: String, family: VAEFamily, models: URL, work: URL, helpers: URL) {
    self.input = input
    self.name = name
    self.family = family
    self.models = models
    self.work = work
    self.helpers = helpers
  }
}

/// Converts one VAE safetensors file to `<name>_vae_f16.ckpt` in the models folder, for the apps that let a model use
/// another VAE. `custom.json` is not touched, and no file is ever replaced.
public enum VAEConversion {
  /// The VAEs the engine's models name themselves: their names are not given away.
  static let officialNames: Set<String> = [
    "flux_1", "flux_2", "sd3", "qwen_image", "qwen_image_2.1", "minimax_h3_image", "ming_image", "seedvr2",
    "hunyuan_video", "wan_v2.1_video", "wan_v2.2_video", "sdxl", "qwen_image_layered", "ltx_2_audio_video",
    "ltx_2.3_audio_video", "minimax_h3", "anything_v3",
  ]

  /// The name without the endings, in the characters a file name of the models folder takes.
  private static func base(for name: String) -> String? {
    let text = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    var safe = String(text.map { $0.isASCII && ($0.isLetter || $0.isNumber || ".-_".contains($0)) ? $0 : "_" })
    for ending in [".ckpt", "_f16", "_vae"] where safe.hasSuffix(ending) { safe.removeLast(ending.count) }
    // No hidden file, and a name the file system takes.
    safe = String(safe.drop { $0 == "." }.prefix(100))
    return safe.contains { $0.isLetter || $0.isNumber } ? safe : nil
  }

  /// `<name>_vae_f16.ckpt`; nil when nothing is left of the name.
  public static func fileName(for name: String) -> String? {
    base(for: name).map { $0 + "_vae_f16.ckpt" }
  }

  /// Why this conversion cannot start, in words for the user; nil when it can.
  public static func problem(input: URL, family: VAEFamily, name: String, models: URL) -> String? {
    guard let base = base(for: name), let file = fileName(for: name) else { return "Give the VAE a name." }
    if officialNames.contains(base) { return "\(file) is the name of an official VAE: choose another." }
    let taken = models.appendingPathComponent(file).path
    if FileManager.default.fileExists(atPath: taken) || FileManager.default.fileExists(atPath: taken + "-tensordata") {
      return "\(file) is already in the models folder: choose another name."
    }
    do {
      guard family.matches(try Safetensors.readHeader(input)) else {
        return "\(input.lastPathComponent) is not a \(family.title) VAE."
      }
    } catch {
      return error.localizedDescription
    }
    return nil
  }

  public static func steps(_ job: VAEJob) -> [WorkStep] {
    /// What the tool is asked to write, in the work folder.
    let made = job.work.appendingPathComponent("vae_f16.ckpt")
    return [
      WorkStep("vae", "Convert the VAE", alwaysRun: true) { context in
        if let problem = problem(input: job.input, family: job.family, name: job.name, models: job.models) {
          throw FiboError.message(problem)
        }
        try Pipeline.removeModelFile(made)
        try await context.exec(
          job.helpers.appendingPathComponent("ModelConverter"),
          [job.family.flag, "-f", job.input.path, "-n", "vae", "-o", job.work.path])
        guard FileManager.default.fileExists(atPath: made.path) else {
          throw FiboError.message("The converter did not write the VAE.")
        }
      },
      WorkStep("place", "Put it in the models folder", alwaysRun: true) { _ in
        guard let file = fileName(for: job.name) else { throw FiboError.message("Give the VAE a name.") }
        let target = job.models.appendingPathComponent(file)
        let manager = FileManager.default
        let data = URL(fileURLWithPath: made.path + "-tensordata")
        let targetData = URL(fileURLWithPath: target.path + "-tensordata")
        guard !manager.fileExists(atPath: target.path), !manager.fileExists(atPath: targetData.path) else {
          throw FiboError.message("\(file) appeared in the models folder meanwhile: nothing was replaced.")
        }
        // The data first: the .ckpt is what the apps list, and it appears only with everything in place.
        if manager.fileExists(atPath: data.path) { try manager.moveItem(at: data, to: targetData) }
        do {
          try manager.moveItem(at: made, to: target)
        } catch {
          // Without its .ckpt the data would only be in the way of the next try.
          if manager.fileExists(atPath: targetData.path) { try? manager.moveItem(at: targetData, to: data) }
          throw error
        }
      },
    ]
  }
}
