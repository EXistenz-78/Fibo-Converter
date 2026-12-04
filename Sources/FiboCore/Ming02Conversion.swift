import CryptoKit
import Foundation

/// The two releases of Ming-Image: same architecture and files, new weights in the DiT, connector and projections.
public enum MingVersion: String, CaseIterable, Identifiable, Sendable {
  case v01 = "0.1"
  case v02 = "0.2"
  public var id: String { rawValue }

  /// 0.1 keeps its old name, so an interrupted run of an earlier app version still resumes.
  public func workFolder(_ base: String) -> String { self == .v01 ? "\(base)-work" : "\(base)-\(rawValue)-work" }
}

/// Ming-Image 0.2 Design. Comfy-Org has no full-precision text encoder of it, so the parts that differ from 0.1
/// (connector, projections, query tokens: 6.3 GB) come from inclusionAI's own repository.
public enum Ming02DesignSources {
  public static let repositoryURL = URL(string: "https://huggingface.co/inclusionAI/Ming-Image-0.2-Design")!

  public static let model = RequiredFile(
    repository: "Comfy-Org/Ming-Image", path: "diffusion_models/ming_image_0.2_design_bf16.safetensors",
    size: 12_309_858_664)
  public static let connector1 = original("connector/model-00001-of-00002.safetensors", 4_996_670_464)
  public static let connector2 = original("connector/model-00002-of-00002.safetensors", 1_178_224_960)
  public static let projections = original("mlp/model.safetensors", 124_837_576)
  public static let encoderFiles = [connector1, connector2, projections]
  public static let all = [model] + encoderFiles
  /// SHA-256 of `encoderFiles`: the other Ming releases have files with the same names and sizes.
  public static let encoderChecksums = [
    "61de36bbaeb01ea90e951e83c5e51d796212a853cbb3bc46bdda145e14580b15",
    "00791834d06a42457fb6f2d54ce20157edee41091da4bdc830b63095be4cefcc",
    "7bb7e09c8f56cc568a22afb9e4dfebfdf1efca06586c7dfcb995588cc984ca44",
  ]

  private static func original(_ path: String, _ size: Int64) -> RequiredFile {
    RequiredFile(repository: "inclusionAI/Ming-Image-0.2-Design", path: path, size: size)
  }
}

/// Writes inclusionAI's connector and projection files as the one file the converter reads: ComfyUI's tensor names,
/// BFloat16.
public enum MingConnectorRepack {
  static func comfyName(_ name: String) -> String? {
    if name == "model.embed_tokens.weight" { return nil }
    if name.hasPrefix("model.") { return "connector." + name.dropFirst("model.".count) }
    return name == "query_tokens_dict.16x16" ? "query_tokens" : name
  }

  /// Round to nearest, ties to even, as PyTorch does.
  static func bfloat16(_ data: Data) -> Data {
    var output = [UInt16](repeating: 0, count: data.count / 4)
    data.withUnsafeBytes { raw in
      for i in 0..<output.count {
        let bits = raw.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self).littleEndian
        output[i] = UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) >> 16).littleEndian
      }
    }
    return output.withUnsafeBufferPointer { Data(buffer: $0) }
  }

  public static func write(_ inputs: [URL], to output: URL) throws {
    var items = [(url: URL, offset: Int, entry: SafetensorsEntry, name: String)]()
    var header = [String: Any]()
    var cursor = 0
    for url in inputs {
      let source = try Safetensors.readHeader(url)
      for entry in source.entries {
        guard let name = comfyName(entry.name) else { continue }
        guard entry.dtype == "F32" || entry.dtype == "BF16" else {
          throw FiboError.message("Tensor \(entry.name) is \(entry.dtype), expected F32 or BF16.")
        }
        guard header[name] == nil else { throw FiboError.message("Tensor \(name) appears twice.") }
        let count = entry.dtype == "F32" ? entry.count / 2 : entry.count
        header[name] = ["dtype": "BF16", "shape": entry.shape, "data_offsets": [cursor, cursor + count]] as [String: Any]
        items.append((url, source.dataStart + entry.begin, entry, name))
        cursor += count
      }
    }
    var json = try JSONSerialization.data(withJSONObject: header, options: [.withoutEscapingSlashes])
    json.append(contentsOf: [UInt8](repeating: 0x20, count: (8 - json.count % 8) % 8))
    try? FileManager.default.removeItem(at: output)
    guard FileManager.default.createFile(atPath: output.path, contents: nil) else {
      throw FiboError.message("Cannot create \(output.path).")
    }
    let out = try FileHandle(forWritingTo: output)
    defer { try? out.close() }
    var length = UInt64(json.count).littleEndian
    try out.write(contentsOf: Data(bytes: &length, count: 8))
    try out.write(contentsOf: json)
    for item in items {
      try Task.checkCancellation()
      try autoreleasepool {
        let handle = try FileHandle(forReadingFrom: item.url)
        defer { try? handle.close() }
        try handle.seek(toOffset: UInt64(item.offset))
        guard let data = try handle.read(upToCount: item.entry.count), data.count == item.entry.count else {
          throw FiboError.message("Unexpected end of \(item.url.lastPathComponent).")
        }
        try out.write(contentsOf: item.entry.dtype == "F32" ? bfloat16(data) : data)
      }
    }
  }

  static func sha256(_ url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while try autoreleasepool(invoking: {
      guard let data = try handle.read(upToCount: 16 * 1024 * 1024), !data.isEmpty else { return false }
      hasher.update(data: data)
      return true
    }) { try Task.checkCancellation() }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
  }
}

public struct Ming02DesignJob: Sendable {
  public var modelFile: URL
  /// In the order of `Ming02DesignSources.encoderFiles`.
  public var encoderFiles: [URL]
  public var encoderChecksums: [String]
  public var models: URL
  public var work: URL
  public var helpers: URL
  public var precision: Precision
  public var sqlite: URL
  /// Set to build the shared files that are missing, so 0.1 need not be converted first.
  public var shared: MingSharedSources?

  public init(
    modelFile: URL, encoderFiles: [URL], encoderChecksums: [String] = Ming02DesignSources.encoderChecksums,
    models: URL, work: URL, helpers: URL, precision: Precision,
    sqlite: URL = URL(fileURLWithPath: "/usr/bin/sqlite3"), shared: MingSharedSources? = nil
  ) {
    self.modelFile = modelFile
    self.encoderFiles = encoderFiles
    self.encoderChecksums = encoderChecksums
    self.models = models
    self.work = work
    self.helpers = helpers
    self.precision = precision
    self.sqlite = sqlite
    self.shared = shared
  }
}

public enum Ming02DesignConversion {
  public static let modelBase = "ming_image_0.2_design"
  public static let textEncoder = "ming_image_ling_mini_2.0_0.2_i8x.ckpt"

  public static func entry(name: String, file: String) throws -> [String: Any] {
    var entry = try MingConversion.entry(name: name, file: file)
    entry["text_encoder"] = textEncoder
    entry["note"] =
      (entry["note"] as? String)?.replacingOccurrences(of: "Ming-Image 0.1 Design ", with: "Ming-Image 0.2 Design ")
    return entry
  }

  public static func steps(_ job: Ming02DesignJob) -> [WorkStep] {
    let repacked = job.work.appendingPathComponent("ming_image_0.2_design_connector.safetensors")
    let check = WorkStep("check", "Check the files of the original repository") { _ in
      for (url, checksum) in zip(job.encoderFiles, job.encoderChecksums) {
        guard try MingConnectorRepack.sha256(url) == checksum else {
          throw FiboError.message(
            "\(url.path) is not the Ming-Image 0.2 Design file (another release has the same name and size).")
        }
      }
    }
    let repack = WorkStep("repack", "Gather the new parts of the text encoder") { _ in
      try FileManager.default.createDirectory(at: job.work, withIntermediateDirectories: true)
      try MingConnectorRepack.write(job.encoderFiles, to: repacked)
    }
    let variant = MingVariant(
      modelBase: modelBase, encoder: textEncoder, connectorBase: "ming_image_ling_mini_2.0_0.2_connector",
      name: "Ming Image 0.2 Design", entry: { try entry(name: $0, file: $1) })
    var steps = variant.steps(
      modelFile: job.modelFile, textEncoderFile: repacked, models: job.models, work: job.work,
      helpers: job.helpers, precision: job.precision, sqlite: job.sqlite)
    steps.insert(contentsOf: [check, repack], at: 1)
    if let shared = job.shared {
      // Before the step that looks for the shared files.
      steps.insert(
        contentsOf: MingShared.steps(shared, models: job.models, work: job.work, helpers: job.helpers), at: 0)
    }
    // The repacked file is only an input of the converter.
    steps.append(
      WorkStep("cleanupRepack", "Remove the gathered file", alwaysRun: true) { _ in
        try Pipeline.removeModelFile(repacked)
      })
    return steps
  }
}
