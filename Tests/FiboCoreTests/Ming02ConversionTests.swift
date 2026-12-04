import CryptoKit
import XCTest

@testable import FiboCore

/// Ming-Image 0.2: same architecture as 0.1, new weights in the DiT, connector and projections.
final class Ming02ConversionTests: XCTestCase {
  var root = URL(fileURLWithPath: "/")
  var models = URL(fileURLWithPath: "/")
  var helpers = URL(fileURLWithPath: "/")

  override func setUpWithError() throws {
    root = FileManager.default.temporaryDirectory.appendingPathComponent("ming02-\(UUID().uuidString)")
    models = root.appendingPathComponent("models")
    helpers = root.appendingPathComponent("helpers")
    for url in [models, helpers] { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true) }
  }

  override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

  @discardableResult
  private func script(_ name: String, _ body: String, in folder: URL? = nil) throws -> URL {
    let url = (folder ?? helpers).appendingPathComponent(name)
    try ("#!/bin/bash\n" + body).write(to: url, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    return url
  }

  private func safetensors(_ name: String, _ tensors: [(String, String, [Int], Data)]) throws -> URL {
    var header = [String: Any](), payload = Data()
    for (key, dtype, shape, data) in tensors {
      header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [payload.count, payload.count + data.count]]
      payload.append(data)
    }
    let json = try JSONSerialization.data(withJSONObject: header)
    var length = UInt64(json.count).littleEndian
    var file = Data(bytes: &length, count: 8)
    file.append(json)
    file.append(payload)
    let url = root.appendingPathComponent(name)
    try file.write(to: url)
    return url
  }

  private func floats(_ values: [UInt32]) -> Data { values.withUnsafeBufferPointer { Data(buffer: $0) } }

  private func originals() throws -> [URL] {
    // 1.0; a tie rounding down to even; a tie rounding up to even; -2.0.
    let weight = floats([0x3F80_0000, 0x3F80_8000, 0x3F81_8000, 0xC000_0000])
    let one = floats([0x3F80_0000])
    return [
      try safetensors(
        "c1.safetensors",
        [("model.embed_tokens.weight", "F32", [1], one), ("model.layers.0.self_attn.q_proj.weight", "F32", [4], weight)]),
      try safetensors("c2.safetensors", [("model.norm.weight", "F32", [1], one)]),
      try safetensors(
        "mlp.safetensors", [("query_tokens_dict.16x16", "F32", [1], one), ("proj_in.weight", "F32", [1], one)]),
    ]
  }

  func testRepackRenamesToComfyNamesAndRoundsToBFloat16() throws {
    let output = root.appendingPathComponent("out.safetensors")
    try MingConnectorRepack.write(try originals(), to: output)
    let header = try Safetensors.readHeader(output)
    XCTAssertEqual(
      Set(header.entries.map(\.name)),
      ["connector.layers.0.self_attn.q_proj.weight", "connector.norm.weight", "query_tokens", "proj_in.weight"])
    XCTAssertEqual(Set(header.entries.map(\.dtype)), ["BF16"])
    let entry = try XCTUnwrap(header.entries.first { $0.name == "connector.layers.0.self_attn.q_proj.weight" })
    XCTAssertEqual(entry.shape, [4])
    let data = try Data(contentsOf: output)
    let bytes = [UInt8](data[(header.dataStart + entry.begin)..<(header.dataStart + entry.end)])
    XCTAssertEqual(bytes, [0x80, 0x3F, 0x80, 0x3F, 0x82, 0x3F, 0x00, 0xC0])
  }

  private func stubTools() throws -> URL {
    try script(
      "ModelConverter",
      """
      c=0; while [ $# -gt 0 ]; do case "$1" in --ming-connector-only) c=1; shift;; -n) n="$2"; shift 2;; -o) o="$2"; shift 2;; -f) f="$2"; shift 2;; *) shift;; esac; done
      [ -e "$f" ] || { echo "missing input $f"; exit 3; }
      case "$n" in *_connector) [ $c = 1 ] || { echo "connector without --ming-connector-only"; exit 4; };; esac
      echo data > "$o/${n}_f16.ckpt"
      """)
    try script(
      "QuantI8x",
      """
      while [ $# -gt 0 ]; do case "$1" in -i) i="$2"; shift 2;; -o) o="$2"; shift 2;; *) shift;; esac; done
      [ -e "$i" ] || { echo "missing input $i"; exit 3; }
      echo data > "$o"
      """)
    return try script("sqlite3", "echo \"$2\" > \"$1.sql\"\n", in: root)
  }

  private func entry(_ file: String) throws -> [String: Any] {
    let list = try JSONSerialization.jsonObject(with: Data(contentsOf: models.appendingPathComponent("custom.json")))
      as! [[String: Any]]
    return try XCTUnwrap(list.first { $0["file"] as? String == file })
  }

  private func input(_ name: String) throws -> URL {
    let url = root.appendingPathComponent(name)
    try Data(name.utf8).write(to: url)
    return url
  }

  private func design02Job(sha: [String]? = nil) throws -> Ming02DesignJob {
    for file in MingLayerOutputs.designFiles {
      try Data(file.utf8).write(to: models.appendingPathComponent(file))
    }
    let sqlite = try stubTools()
    let files = try originals()
    let real = try files.map { SHA256.hash(data: try Data(contentsOf: $0)).map { String(format: "%02x", $0) }.joined() }
    return Ming02DesignJob(
      modelFile: try input("model.safetensors"), encoderFiles: files, encoderChecksums: sha ?? real,
      models: models, work: models.appendingPathComponent("_w"), helpers: helpers, precision: .eightBitS,
      sqlite: sqlite)
  }

  func testDesign02BuildsItsEncoderFromDesign01AndRegisters() async throws {
    let job = try design02Job()
    try await WorkRunner().run(Ming02DesignConversion.steps(job), work: job.work) { _ in }
    let fm = FileManager.default
    XCTAssertTrue(fm.fileExists(atPath: models.appendingPathComponent("ming_image_0.2_design_i8x.ckpt").path))
    XCTAssertFalse(fm.fileExists(atPath: models.appendingPathComponent("ming_image_0.2_design_f16.ckpt").path))
    let encoder = models.appendingPathComponent("ming_image_ling_mini_2.0_0.2_i8x.ckpt")
    XCTAssertEqual(try String(contentsOf: encoder, encoding: .utf8), "ming_image_ling_mini_2.0_i8x.ckpt")
    let entry = try entry("ming_image_0.2_design_i8x.ckpt")
    XCTAssertEqual(entry["name"] as? String, "Ming Image 0.2 Design (8-bit S)")
    XCTAssertEqual(entry["text_encoder"] as? String, "ming_image_ling_mini_2.0_0.2_i8x.ckpt")
    XCTAssertEqual(entry["is_consistency_model"] as? Bool, true)
    XCTAssertTrue((entry["note"] as? String)?.hasPrefix("Ming-Image 0.2 Design ") == true)
  }

  /// The 0.1 and 0.2 original files have the same names and sizes: only the checksum tells them apart.
  func testDesign02RefusesOriginalsOfAnotherRelease() async throws {
    let job = try design02Job(sha: [String](repeating: String(repeating: "0", count: 64), count: 3))
    do {
      try await WorkRunner().run(Ming02DesignConversion.steps(job), work: job.work) { _ in }
      XCTFail("expected a failure")
    } catch {
      XCTAssertTrue("\(error)".contains("not the Ming-Image 0.2 Design file"), "\(error)")
    }
  }

  func testLayer02WritesItsOwnFilesWithTheSameGuidanceAs01() async throws {
    for file in MingLayerOutputs.designFiles {
      try Data(file.utf8).write(to: models.appendingPathComponent(file))
    }
    let sqlite = try stubTools()
    let job = MingLayerJob(
      modelFile: try input("layer.safetensors"), textEncoderFile: try input("encoder.safetensors"),
      models: models, work: models.appendingPathComponent("_w"), helpers: helpers, precision: .eightBitS,
      sqlite: sqlite, version: .v02)
    try await WorkRunner().run(MingLayerConversion.steps(job), work: job.work) { _ in }
    let entry = try entry("ming_image_0.2_design_layer_i8x.ckpt")
    XCTAssertEqual(entry["name"] as? String, "Ming Image 0.2 Design-Layer (8-bit S)")
    XCTAssertEqual(entry["text_encoder"] as? String, "ming_image_ling_mini_2.0_0.2_layer_i8x.ckpt")
    XCTAssertTrue((entry["note"] as? String)?.contains("guidance 3,") == true)
  }

  /// Tools that write what the real ones write, so the shared files can be built from nothing.
  private func standaloneTools() throws -> URL {
    let sqlite = try stubTools()
    try script(
      "ModelConverter",
      """
      t=; while [ $# -gt 0 ]; do case "$1" in --ming-text-encoder) t=enc; shift;; --ming-connector-only) t=con; shift;; -n) n="$2"; shift 2;; -o) o="$2"; shift 2;; -f) f="$2"; shift 2;; *) shift;; esac; done
      [ -e "$f" ] || { echo "missing input $f"; exit 3; }
      echo "from $(basename "$f")" > "$o/${n}_f16.ckpt"
      [ "$t" = enc ] && echo '{}' > "$o/${n}_tokenizer.json"
      exit 0
      """)
    try script(
      "QuantI8x",
      """
      while [ $# -gt 0 ]; do case "$1" in -i) i="$2"; shift 2;; -o) o="$2"; shift 2;; *) shift;; esac; done
      [ -e "$i" ] || { echo "missing input $i"; exit 3; }
      cp "$i" "$o"
      exit 0
      """)
    return sqlite
  }

  func testDesign02AloneBuildsTheSharedFiles() async throws {
    let sqlite = try standaloneTools()
    let files = try originals()
    let sums = try files.map { try MingConnectorRepack.sha256($0) }
    let job = Ming02DesignJob(
      modelFile: try input("model.safetensors"), encoderFiles: files, encoderChecksums: sums, models: models,
      work: models.appendingPathComponent("_w"), helpers: helpers, precision: .eightBitS, sqlite: sqlite,
      shared: MingSharedSources(encoderFile: try input("encoder01.safetensors"), vaeFile: try input("vae.safetensors")))
    try await WorkRunner().run(Ming02DesignConversion.steps(job), work: job.work) { _ in }
    XCTAssertFalse(MingLayerOutputs.designFiles.contains(MingOutputs.textEncoder + "-tensordata"))
    for file in MingLayerOutputs.designFiles + ["ming_image_0.2_design_i8x.ckpt", Ming02DesignConversion.textEncoder] {
      XCTAssertTrue(FileManager.default.fileExists(atPath: models.appendingPathComponent(file).path), file)
    }
    // Only the 0.2 model is registered: no 0.1 model was converted.
    let list = try JSONSerialization.jsonObject(with: Data(contentsOf: models.appendingPathComponent("custom.json")))
      as! [[String: Any]]
    XCTAssertEqual(list.map { $0["file"] as? String }, ["ming_image_0.2_design_i8x.ckpt"])
  }

  func testSharedFilesAlreadyThereAreNeverOverwritten() async throws {
    let sqlite = try standaloneTools()
    for file in MingLayerOutputs.designFiles where file != MingOutputs.vae {
      try Data("mine".utf8).write(to: models.appendingPathComponent(file))
    }
    let job = MingLayerJob(
      modelFile: try input("layer.safetensors"), textEncoderFile: try input("encoder.safetensors"),
      models: models, work: models.appendingPathComponent("_w"), helpers: helpers, precision: .eightBitS,
      sqlite: sqlite, version: .v02,
      shared: MingSharedSources(encoderFile: nil, vaeFile: try input("vae.safetensors")))
    try await WorkRunner().run(MingLayerConversion.steps(job), work: job.work) { _ in }
    for file in [MingOutputs.textEncoder, MingOutputs.tokenizer, MingOutputs.vision] {
      XCTAssertEqual(try String(contentsOf: models.appendingPathComponent(file), encoding: .utf8), "mine", file)
    }
    XCTAssertTrue(FileManager.default.fileExists(atPath: models.appendingPathComponent(MingOutputs.vae).path))
  }

  func testWhatSharedSourcesAreNeeded() throws {
    XCTAssertEqual(MingShared.needs(in: models), .init(encoder: true, vae: true))
    for file in MingLayerOutputs.designFiles where file != MingOutputs.vae {
      try Data().write(to: models.appendingPathComponent(file))
    }
    XCTAssertEqual(MingShared.needs(in: models), .init(encoder: false, vae: true))
  }

  func testSources02() {
    XCTAssertEqual(
      MingLayerSources.files(.v02).map(\.name),
      ["ming_image_0.2_design_layer_bf16.safetensors", "ming_image_0.2_ling_mini_2.0_layer_bf16.safetensors"])
    XCTAssertEqual(MingLayerSources.files(.v01), MingLayerSources.all)
    XCTAssertEqual(
      Ming02DesignSources.all.map(\.size), [12_309_858_664, 4_996_670_464, 1_178_224_960, 124_837_576])
    XCTAssertEqual(
      Ming02DesignSources.connector1.url.absoluteString,
      "https://huggingface.co/inclusionAI/Ming-Image-0.2-Design/resolve/main/connector/model-00001-of-00002.safetensors?download=true")
  }
}

/// The Ming-Image 0.2 Design conversion with the real tools and weights. Skipped unless MING02_REAL_SOURCES (the folder
/// with the four files), MING_REAL_HELPERS and MING02_REAL_MODELS (a folder with 0.1 Design converted) are set.
final class Ming02RealConversionTests: XCTestCase {
  func testRealDesign02Conversion() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let sources = env["MING02_REAL_SOURCES"], let helpers = env["MING_REAL_HELPERS"],
      let models = env["MING02_REAL_MODELS"]
    else { throw XCTSkip("no real Ming 0.2 files") }
    let located = FiboSources.locate(Ming02DesignSources.all, in: URL(fileURLWithPath: sources))
    let folder = URL(fileURLWithPath: models)
    let job = Ming02DesignJob(
      modelFile: try XCTUnwrap(located[Ming02DesignSources.model]),
      encoderFiles: try Ming02DesignSources.encoderFiles.map { try XCTUnwrap(located[$0]) },
      models: folder, work: folder.appendingPathComponent("_ming-work"), helpers: URL(fileURLWithPath: helpers),
      precision: .eightBitS,
      // Set to try the conversion in a folder without 0.1.
      shared: env["MING_SHARED_ENCODER"].map {
        MingSharedSources(
          encoderFile: URL(fileURLWithPath: $0), vaeFile: env["MING_SHARED_VAE"].map { URL(fileURLWithPath: $0) })
      })
    try await WorkRunner().run(Ming02DesignConversion.steps(job), work: job.work) { print($0) }
  }
}

/// The two releases share step names: a shared work folder would let one skip steps the other has done.
final class MingWorkFolderTests: XCTestCase {
  func testEachReleaseResumesFromItsOwnFolder() {
    XCTAssertEqual(MingVersion.v01.workFolder("_ming"), "_ming-work")
    XCTAssertEqual(MingVersion.v02.workFolder("_ming"), "_ming-0.2-work")
    XCTAssertEqual(MingVersion.v02.workFolder("_ming-layer"), "_ming-layer-0.2-work")
  }
}
