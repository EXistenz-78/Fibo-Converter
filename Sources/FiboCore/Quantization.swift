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
    format == .i8x && ["fibo2", "ming_image", "kandinsky_sr"].contains(version)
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
