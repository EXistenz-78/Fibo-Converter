import Foundation

/// The files every Ming model uses: the Ling text encoder (with its tokenizer), the vision tower and the VAE. 0.1
/// Design's conversion writes them; without it, 0.2 builds them from these sources.
public struct MingSharedSources: Sendable {
  /// A full ComfyUI Ming text encoder (language model, vision tower and tokenizer included).
  public var encoderFile: URL?
  public var vaeFile: URL?

  public init(encoderFile: URL?, vaeFile: URL?) {
    self.encoderFile = encoderFile
    self.vaeFile = vaeFile
  }
}

public enum MingShared {
  public struct Needs: Equatable, Sendable {
    /// The full text encoder file: for the text encoder, the tokenizer or the vision tower.
    public var encoder: Bool
    public var vae: Bool
    public init(encoder: Bool, vae: Bool) {
      self.encoder = encoder
      self.vae = vae
    }
  }

  /// The quantizer writes one file; a -tensordata next to it, when there is one, goes with it.
  private static let encoderFiles = [MingOutputs.textEncoder, MingOutputs.tokenizer]

  private static func exist(_ names: [String], in folder: URL) -> Bool {
    names.allSatisfy { FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path) }
  }

  public static func needs(in models: URL) -> Needs {
    Needs(
      encoder: !exist(encoderFiles + [MingOutputs.vision], in: models), vae: !exist([MingOutputs.vae], in: models))
  }

  /// Each file is made in the work folder and moved into `folder` when complete, so an interrupted run never leaves a
  /// partial file that looks ready. Files already there are not touched.
  static func steps(_ sources: MingSharedSources, models folder: URL, work: URL, helpers: URL) -> [WorkStep] {
    let converter = helpers.appendingPathComponent("ModelConverter")
    let quantizer = helpers.appendingPathComponent("QuantI8x")
    let temporary = work.appendingPathComponent("shared")

    @Sendable func required(_ url: URL?, _ what: String) throws -> URL {
      guard let url else { throw FiboError.message("The \(what) file is needed to build the shared Ming files.") }
      try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: true)
      return url
    }
    @Sendable func install(_ names: [String]) throws {
      for name in names {
        let source = temporary.appendingPathComponent(name)
        let target = folder.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: source.path) else {
          if FileManager.default.fileExists(atPath: target.path) { continue }
          throw FiboError.message("The tools did not write \(name).")
        }
        // An incomplete set is replaced as a whole: its parts belong together.
        try Pipeline.removeModelFile(target)
        try FileManager.default.moveItem(at: source, to: target)
      }
    }

    return [
      WorkStep("sharedEncoder", "Build the shared text encoder (language model)") { context in
        if exist(encoderFiles, in: folder) { return }
        let source = try required(sources.encoderFile, "text encoder")
        let f16 = temporary.appendingPathComponent(MingOutputs.textEncoderF16)
        try Pipeline.removeModelFile(f16)
        try await context.exec(
          converter,
          ["--ming-text-encoder", "-f", source.path, "-n", MingOutputs.textEncoderBase, "-o", temporary.path])
        try await context.exec(
          quantizer,
          [
            "-i", f16.path, "-m", "ming_image", "-o", temporary.appendingPathComponent(MingOutputs.textEncoder).path,
            "--text-encoder",
          ])
        try Pipeline.removeModelFile(f16)
        let data = MingOutputs.textEncoder + "-tensordata"
        let made = FileManager.default.fileExists(atPath: temporary.appendingPathComponent(data).path)
        try install(encoderFiles + (made ? [data] : []))
      },
      WorkStep("sharedVision", "Build the shared vision tower") { context in
        if exist([MingOutputs.vision], in: folder) { return }
        let source = try required(sources.encoderFile, "text encoder")
        try await context.exec(
          converter, ["--ming-vision", "-f", source.path, "-n", MingOutputs.visionBase, "-o", temporary.path])
        try install([MingOutputs.vision])
      },
      WorkStep("sharedVAE", "Build the shared VAE") { context in
        if exist([MingOutputs.vae], in: folder) { return }
        let source = try required(sources.vaeFile, "VAE")
        try await context.exec(
          converter, ["--ming-vae", "-f", source.path, "-n", MingOutputs.vaeBase, "-o", temporary.path])
        try install([MingOutputs.vae])
      },
    ]
  }
}
