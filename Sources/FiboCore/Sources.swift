import Foundation

/// The three files of briaai/Fibo-2.0-edit-turbo the converter needs. Browsers save them flat in
/// Downloads, so they are recognised by name and exact size, wherever they sit under the folder.
public struct RequiredFile: Identifiable, Hashable, Sendable {
  public var id: String { repository + "/" + path }
  /// Hugging Face repository, "owner/name".
  public var repository: String
  /// Path inside the Hugging Face repository.
  public var path: String
  public var size: Int64
  public var name: String { (path as NSString).lastPathComponent }
  public var folder: String { (path as NSString).deletingLastPathComponent }
  public var url: URL {
    URL(string: "https://huggingface.co/\(repository)/resolve/main/\(path)?download=true")!
  }
  public init(repository: String = "briaai/Fibo-2.0-edit-turbo", path: String, size: Int64) {
    self.repository = repository
    self.path = path
    self.size = size
  }
}

public enum FiboSources {
  public static let repositoryURL = URL(string: "https://huggingface.co/briaai/Fibo-2.0-edit-turbo")!
  public static let licenseURL = URL(string: "https://creativecommons.org/licenses/by-nc/4.0/")!

  public static let shard1 = RequiredFile(
    path: "transformer/diffusion_pytorch_model-00001-of-00002.safetensors", size: 9_991_176_550)
  public static let shard2 = RequiredFile(
    path: "transformer/diffusion_pytorch_model-00002-of-00002.safetensors", size: 6_263_592_868)
  public static let textEncoder = RequiredFile(
    path: "text_encoder/model.safetensors", size: 8_875_719_408)
  public static let all = [shard1, shard2, textEncoder]

  /// Looks for each required file under `folder` (three levels deep). Missing files map to nil.
  public static func locate(in folder: URL) -> [RequiredFile: URL] {
    locate(all, in: folder, acceptingNumberedCopies: true)
  }

  /// Looks for the given files under `folder`. With `acceptingNumberedCopies` a name the browser numbered
  /// ("name (1)", "name-1") also counts: for files other models share the name of, where the size tells them apart.
  public static func locate(
    _ files: [RequiredFile], in folder: URL, acceptingNumberedCopies: Bool = false
  ) -> [RequiredFile: URL] {
    let all = files
    var found = [RequiredFile: URL]()
    let manager = FileManager.default
    guard
      let enumerator = manager.enumerator(
        at: folder, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
        options: [.skipsHiddenFiles, .skipsPackageDescendants])
    else { return found }
    for case let url as URL in enumerator {
      if enumerator.level > 3 { enumerator.skipDescendants() }
      let name = url.lastPathComponent
      let named = all.filter { file in
        found[file] == nil
          && (file.name == name || (acceptingNumberedCopies && isNumberedCopy(name, of: file.name)))
      }
      guard !named.isEmpty,
        let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
        values.isRegularFile == true,
        let file = named.first(where: { $0.size == Int64(values.fileSize ?? -1) })
      else { continue }
      found[file] = url
    }
    return found
  }

  private static func isNumberedCopy(_ name: String, of original: String) -> Bool {
    let stem = NSRegularExpression.escapedPattern(for: (original as NSString).deletingPathExtension)
    let ext = NSRegularExpression.escapedPattern(for: (original as NSString).pathExtension)
    return name.range(of: "^\(stem)( \\([0-9]+\\)|-[0-9]+)\\.\(ext)$", options: .regularExpression) != nil
  }
}

public enum Precision: String, CaseIterable, Identifiable, Sendable {
  case eightBitS, full, both
  public var id: String { rawValue }
  public var makesI8x: Bool { self != .full }
  public var keepsF16: Bool { self != .eightBitS }
}

/// Names of the files the converter writes in the models folder.
public enum FiboOutputs {
  public static let modelBase = "fibo_2_edit_turbo"
  public static let textEncoderBase = "fibo_2_qwen_3_vl_4b"
  public static func model(_ suffix: String) -> String { "\(modelBase)_\(suffix).ckpt" }
  public static func textEncoder(_ suffix: String) -> String {
    "\(textEncoderBase)_\(suffix).ckpt"
  }
}
