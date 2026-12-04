import Foundation

public enum QuantFormat: String, CaseIterable, Sendable { case i8x, q8p, q6p }

/// A diffusion model of the models folder, as the Quantize tab shows it.
public struct QuantRow: Identifiable, Sendable {
  public enum Status: Equatable, Sendable {
    case unquantized
    case quantized([String])
    case unsupported(String)
    case missing
  }
  public var id: String { file }
  public var file: String
  public var name: String
  public var version: String
  public var bytes: Int64
  public var status: Status
  public var formats: [QuantFormat]
  /// The model's custom.json entry as JSON, or the engine's specification when it has none.
  public var specification: Data
}

public enum Quantization {
  public static func isVerified(version: String, format: QuantFormat) -> Bool {
    format == .i8x && ["fibo2", "ming_image", "kandinsky_sr", "moss_image"].contains(version)
  }

  public static func outputName(for file: String, format: QuantFormat) -> String {
    var base = (file as NSString).deletingPathExtension
    for suffix in ["_f16", "_bf16"] where base.hasSuffix(suffix) {
      base.removeLast(suffix.count)
      break
    }
    return "\(base)_\(format.rawValue).ckpt"
  }

  /// Joins `QuantI8x --list`'s output with custom.json: unquantized models first, then by name.
  public static func rows(listing: Data, customJSON: Data?, folder: URL) throws -> [QuantRow] {
    guard let listed = try? JSONSerialization.jsonObject(with: listing) as? [[String: Any]]
    else { throw FiboError.message("The model list could not be read.") }
    var entries = [[String: Any]]()
    if let customJSON {
      guard let list = try? JSONSerialization.jsonObject(with: customJSON) as? [[String: Any]]
      else { throw FiboError.message("custom.json is not a list of models.") }
      entries = list
    }
    var custom = [String: [String: Any]]()
    for entry in entries {
      if let file = entry["file"] as? String { custom[file] = entry }
    }

    func bytes(_ file: String) -> Int64 {
      [file, file + "-tensordata"].reduce(0) { total, name in
        let path = folder.appendingPathComponent(name).path
        let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? NSNumber
        return total + (size?.int64Value ?? 0)
      }
    }

    var rows = [QuantRow]()
    for model in listed {
      guard let file = model["file"] as? String, let version = model["version"] as? String
      else { continue }
      let codecs = model["codecs"] as? [String] ?? []
      let formats = (model["formats"] as? [String] ?? []).compactMap(QuantFormat.init)
      let status: QuantRow.Status
      if let error = model["error"] as? String {
        status = .unsupported(error)
      } else if !codecs.isEmpty {
        status = .quantized(codecs)
      } else if formats.isEmpty {
        status = .unsupported("This family cannot be quantized.")
      } else {
        status = .unquantized
      }
      let entry = custom.removeValue(forKey: file)
      let specification = entry ?? model["specification"] as? [String: Any] ?? [:]
      rows.append(
        QuantRow(
          file: file, name: entry?["name"] as? String ?? model["name"] as? String ?? file,
          version: version, bytes: bytes(file), status: status,
          formats: status == .unquantized ? formats : [],
          specification: try JSONSerialization.data(withJSONObject: specification)))
    }
    // Entries the engine did not list: their file is gone, or it dropped the entry.
    for (file, entry) in custom {
      let exists = FileManager.default.fileExists(atPath: folder.appendingPathComponent(file).path)
      rows.append(
        QuantRow(
          file: file, name: entry["name"] as? String ?? file,
          version: entry["version"] as? String ?? "?", bytes: bytes(file),
          status: exists ? .unsupported("The engine does not read this custom.json entry.") : .missing,
          formats: [], specification: try JSONSerialization.data(withJSONObject: entry)))
    }
    return rows.sorted {
      let first = $0.status == .unquantized, second = $1.status == .unquantized
      if first != second { return first }
      return $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending
    }
  }
}

public struct QuantizeJob: Sendable {
  public var row: QuantRow
  public var format: QuantFormat
  public var models: URL
  public var work: URL
  public var helpers: URL
  public var overwrite: Bool
  /// Free bytes on the models volume; nil asks the volume.
  public var freeBytes: Int64?

  public init(
    row: QuantRow, format: QuantFormat, models: URL, work: URL, helpers: URL, overwrite: Bool = false,
    freeBytes: Int64? = nil
  ) {
    self.row = row
    self.format = format
    self.models = models
    self.work = work
    self.helpers = helpers
    self.overwrite = overwrite
    self.freeBytes = freeBytes
  }

  public var outputName: String { Quantization.outputName(for: row.file, format: format) }
  public var output: URL { models.appendingPathComponent(outputName) }
}

extension Quantization {
  public static func customJSONEntry(for job: QuantizeJob) throws -> [String: Any] {
    guard let source = try JSONSerialization.jsonObject(with: job.row.specification) as? [String: Any]
    else { throw FiboError.message("The model specification is missing.") }
    // Every reference to the source file, not only "file": Krea 2 also names it as "clip_encoder".
    var entry = source.mapValues { renaming($0, from: job.row.file, to: job.outputName) }
    entry["file"] = job.outputName
    entry["name"] = "\(job.row.name) (\(job.format.rawValue))"
    return entry
  }

  private static func renaming(_ value: Any, from old: String, to new: String) -> Any {
    switch value {
    case let text as String: return text == old ? new : text
    case let list as [Any]: return list.map { renaming($0, from: old, to: new) }
    case let object as [String: Any]: return object.mapValues { renaming($0, from: old, to: new) }
    default: return value
    }
  }

  /// Both steps always run: a quantization is never resumed from an earlier one.
  public static func steps(_ job: QuantizeJob) -> [WorkStep] {
    let partial = job.models.appendingPathComponent(job.outputName + ".partial")
    return [
      WorkStep("quantize", "Quantize to \(job.format.rawValue)", alwaysRun: true) { context in
        let manager = FileManager.default
        if !job.overwrite && manager.fileExists(atPath: job.output.path) {
          throw FiboError.message("\(job.outputName) already exists.")
        }
        let free =
          job.freeBytes
          ?? (try? job.models.resourceValues(forKeys: [.volumeAvailableCapacityKey]))?
          .volumeAvailableCapacity.map(Int64.init)
        if let free, free < job.row.bytes {
          throw FiboError.message("Not enough free space in the models folder.")
        }
        try Pipeline.removeModelFile(partial)
        defer { try? Pipeline.removeModelFile(partial) }
        try await context.exec(
          job.helpers.appendingPathComponent("QuantI8x"),
          [
            "-i", job.models.appendingPathComponent(job.row.file).path, "-m", job.row.version, "-o",
            partial.path, "--format", job.format.rawValue,
          ])
        // A leftover -tensordata of an earlier output would not belong to the new file.
        try Pipeline.removeModelFile(job.output)
        try manager.moveItem(at: partial, to: job.output)
      },
      WorkStep("register", "Add to the library (custom.json)", alwaysRun: true) { context in
        if let backup = try CustomJSON.register([customJSONEntry(for: job)], in: job.models) {
          context.log("Backup of custom.json: \(backup.lastPathComponent)")
        }
      },
    ]
  }
}

extension Quantization {
  /// `QuantI8x --list`'s standard output (the models of the folder, as JSON).
  public static func list(models: URL, helpers: URL) async throws -> Data {
    try await Task.detached {
      let process = Process()
      process.executableURL = helpers.appendingPathComponent("QuantI8x")
      process.arguments = ["--list", models.path]
      let output = Pipe()
      // Errors go to a file: two pipes read one after the other could block the tool.
      let errors = FileManager.default.temporaryDirectory.appendingPathComponent("quant-\(UUID().uuidString).err")
      FileManager.default.createFile(atPath: errors.path, contents: nil)
      defer { try? FileManager.default.removeItem(at: errors) }
      process.standardOutput = output
      process.standardError = try FileHandle(forWritingTo: errors)
      try process.run()
      let data = output.fileHandleForReading.readDataToEndOfFile()
      process.waitUntilExit()
      guard process.terminationStatus == 0 else {
        let text = (try? String(contentsOf: errors, encoding: .utf8)) ?? ""
        throw FiboError.message("The models could not be listed.\n\(text.suffix(600))")
      }
      return data
    }.value
  }
}
