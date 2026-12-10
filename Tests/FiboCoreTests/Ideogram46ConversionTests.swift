import XCTest

@testable import FiboCore

final class Ideogram46ConversionTests: XCTestCase {
  private var root: URL!
  private var helpers: URL!
  private var models: URL!
  private let manager = FileManager.default

  private let f16 = "ideogram_4_6_dev_f16.ckpt"
  private let i8x = "ideogram_4_6_dev_i8x.ckpt"

  /// Stand-in tools that accept only the engine's real options.
  override func setUpWithError() throws {
    root = manager.temporaryDirectory.appendingPathComponent("ig46-\(UUID().uuidString)")
    helpers = root.appendingPathComponent("helpers")
    models = root.appendingPathComponent("models")
    for url in [helpers!, models!] { try manager.createDirectory(at: url, withIntermediateDirectories: true) }
    try script(
      "ModelConverter",
      """
      k=0; while [ $# -gt 0 ]; do case "$1" in --ideogram-4-6) k=1; shift;; -n) n="$2"; shift 2;; -o) o="$2"; shift 2;; -f) f="$2"; shift 2;; *) exit 4;; esac; done
      [ $k = 1 ] && [ -e "$f" ] || exit 3
      echo new > "$o/${n}_f16.ckpt"; echo newdata > "$o/${n}_f16.ckpt-tensordata"
      """)
    try script(
      "QuantI8x",
      """
      while [ $# -gt 0 ]; do case "$1" in -i) i="$2"; shift 2;; -m) m="$2"; shift 2;; -o) o="$2"; shift 2;; *) exit 4;; esac; done
      [ -e "$i" ] && [ "$m" = "ideogram_4" ] || exit 5
      echo data > "$o"
      """)
  }
  override func tearDownWithError() throws { try? manager.removeItem(at: root) }

  private func script(_ name: String, _ body: String) throws {
    let url = helpers.appendingPathComponent(name)
    try ("#!/bin/bash\n" + body).write(to: url, atomically: true, encoding: .utf8)
    try manager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
  }

  private func shard(_ name: String, tensor: String) throws -> URL {
    let header = try JSONSerialization.data(
      withJSONObject: [tensor: ["dtype": "F32", "shape": [1], "data_offsets": [0, 4]]])
    var length = UInt64(header.count).littleEndian
    var data = Data(bytes: &length, count: 8)
    data.append(header)
    data.append(Data(count: 4))
    let url = root.appendingPathComponent(name)
    try data.write(to: url)
    return url
  }

  /// A sparse file of exactly the given size.
  private func file(_ name: String, size: Int64, in folder: URL) throws {
    let url = folder.appendingPathComponent(name)
    manager.createFile(atPath: url.path, contents: nil)
    let handle = try FileHandle(forWritingTo: url)
    try handle.truncate(atOffset: UInt64(size))
    try handle.close()
  }

  private func convert(_ precision: Precision) async throws -> URL {
    let job = Ideogram46Job(
      shard1: try shard("a.safetensors", tensor: "a"), shard2: try shard("b.safetensors", tensor: "b"),
      models: models, work: models.appendingPathComponent("_w"), helpers: helpers, precision: precision)
    try await WorkRunner().run(Ideogram46Conversion.steps(job), work: job.work) { _ in }
    return job.work
  }

  private func registered() throws -> [String] {
    let list = try JSONSerialization.jsonObject(
      with: Data(contentsOf: models.appendingPathComponent("custom.json"))) as? [[String: Any]]
    return list?.compactMap { $0["file"] as? String } ?? []
  }
  private func exists(_ name: String) -> Bool {
    manager.fileExists(atPath: models.appendingPathComponent(name).path)
  }

  func testSourcesAreTheTwoTransformerShards() {
    XCTAssertEqual(
      Ideogram46Conversion.shard1.url.absoluteString,
      "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/resolve/main/transformer/diffusion_pytorch_model-00001-of-00002.safetensors?download=true")
    XCTAssertEqual(Ideogram46Conversion.shard1.size, 9_968_337_928)
    XCTAssertEqual(Ideogram46Conversion.shard2.name, "diffusion_pytorch_model-00002-of-00002.safetensors")
    XCTAssertEqual(Ideogram46Conversion.shard2.size, 8_595_041_952)
  }

  func testCustomJSONEntry() {
    let entry = Ideogram46Conversion.customJSONEntry(file: i8x)
    XCTAssertEqual(entry["version"] as? String, "ideogram_4")
    XCTAssertEqual(entry["file"] as? String, i8x)
    XCTAssertEqual(entry["name"] as? String, "Ideogram 4.6 dev (8-bit S)")
    XCTAssertEqual(entry["text_encoder"] as? String, "qwen_3_vl_8b_instruct_q8p.ckpt")
    XCTAssertEqual(entry["autoencoder"] as? String, "flux_2_vae_f16.ckpt")
    // The keys the engine's Specification cannot do without: lacking one, it drops the entry silently.
    XCTAssertEqual(entry["prefix"] as? String, "")
    XCTAssertEqual(entry["upcast_attention"] as? Bool, false)
    XCTAssertEqual(entry["default_scale"] as? Int, 16)
    XCTAssertEqual((entry["objective"] as? [String: [String: Int]])?["u"]?["condition_scale"], 1000)
    XCTAssertNotNil((entry["noise_discretization"] as? [String: Any])?["rf"])
    XCTAssertEqual(entry["modifier"] as? String, "kontext")
    let note = entry["note"] as? String ?? ""
    for setting in ["12 steps", "guidance 1", "Shift 1", "DDIM Trailing"] {
      XCTAssertTrue(note.contains(setting), setting)
    }
    XCTAssertEqual(Ideogram46Conversion.customJSONEntry(file: f16)["name"] as? String, "Ideogram 4.6 dev")
  }

  /// Fibo's shards have the same names: a browser saves Ideogram's with a number added.
  func testLocateAcceptsBrowserRenamedFiles() throws {
    let downloads = root.appendingPathComponent("downloads")
    try manager.createDirectory(at: downloads, withIntermediateDirectories: true)
    try file("diffusion_pytorch_model-00001-of-00002.safetensors", size: FiboSources.shard1.size, in: downloads)
    XCTAssertTrue(Ideogram46Conversion.locate(in: downloads).isEmpty)
    try file(
      "diffusion_pytorch_model-00001-of-00002 (1).safetensors", size: Ideogram46Conversion.shard1.size,
      in: downloads)
    try file(
      "diffusion_pytorch_model-00002-of-00002-1.safetensors", size: Ideogram46Conversion.shard2.size,
      in: downloads)
    let found = Ideogram46Conversion.locate(in: downloads)
    XCTAssertEqual(
      found[Ideogram46Conversion.shard1]?.lastPathComponent,
      "diffusion_pytorch_model-00001-of-00002 (1).safetensors")
    XCTAssertEqual(
      found[Ideogram46Conversion.shard2]?.lastPathComponent,
      "diffusion_pytorch_model-00002-of-00002-1.safetensors")
  }

  /// Ideogram 4.6's shards have Fibo's names: with those downloaded first, the browser numbers Fibo's.
  func testFiboFindsItsShardsAlsoWhenTheBrowserNumberedThem() throws {
    let downloads = root.appendingPathComponent("downloads")
    try manager.createDirectory(at: downloads, withIntermediateDirectories: true)
    try file("diffusion_pytorch_model-00001-of-00002.safetensors", size: Ideogram46Conversion.shard1.size, in: downloads)
    try file("diffusion_pytorch_model-00001-of-00002 (1).safetensors", size: FiboSources.shard1.size, in: downloads)
    try file("diffusion_pytorch_model-00002-of-00002-1.safetensors", size: FiboSources.shard2.size, in: downloads)
    let found = FiboSources.locate(in: downloads)
    XCTAssertEqual(
      found[FiboSources.shard1]?.lastPathComponent, "diffusion_pytorch_model-00001-of-00002 (1).safetensors")
    XCTAssertEqual(
      found[FiboSources.shard2]?.lastPathComponent, "diffusion_pytorch_model-00002-of-00002-1.safetensors")
  }

  func testMissingDependencies() throws {
    XCTAssertEqual(
      Ideogram46Conversion.missingDependencies(in: models),
      ["qwen_3_vl_8b_instruct_q8p.ckpt", "flux_2_vae_f16.ckpt"])
    try Data([1]).write(to: models.appendingPathComponent("qwen_3_vl_8b_instruct_q8p.ckpt"))
    try Data([1]).write(to: models.appendingPathComponent("flux_2_vae_f16.ckpt"))
    XCTAssertEqual(Ideogram46Conversion.missingDependencies(in: models), [])
  }

  func testStepsMergeConvertQuantizeAndRegister() async throws {
    let work = try await convert(.eightBitS)
    XCTAssertTrue(exists(i8x))
    XCTAssertFalse(exists(f16))
    XCTAssertEqual(try registered(), [i8x])
    // The merged copy of the two shards (18 GB for real) goes as soon as it has been converted.
    XCTAssertFalse(
      manager.fileExists(atPath: work.appendingPathComponent("ideogram_4_6_merged.safetensors").path))
  }

  func testFullPrecisionEndsInTheModelsFolder() async throws {
    _ = try await convert(.both)
    XCTAssertTrue(exists(f16))
    XCTAssertTrue(exists(f16 + "-tensordata"))
    XCTAssertEqual(try registered(), [f16, i8x])
  }
}
