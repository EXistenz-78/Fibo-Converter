import XCTest

@testable import FiboCore

final class KandinskySRConversionTests: XCTestCase {
  func testCustomJSONEntryNamesFamilyAutoencoderAndFile() {
    let entry = KandinskySRConversion.customJSONEntry(file: "kandinsky_image_sr_2_0_i8x.ckpt")
    XCTAssertEqual(entry["version"] as? String, "kandinsky_sr")
    // No modifier, as the engine's own entries: a custom entry replaces the built-in one of the same file.
    XCTAssertNil(entry["modifier"])
    // The keys the engine's Specification cannot do without: lacking one, it drops the entry silently.
    XCTAssertEqual(entry["prefix"] as? String, "")
    XCTAssertEqual(entry["upcast_attention"] as? Bool, false)
    XCTAssertEqual(entry["autoencoder"] as? String, "flux_1_vae_f16.ckpt")
    XCTAssertEqual(entry["file"] as? String, "kandinsky_image_sr_2_0_i8x.ckpt")
    XCTAssertEqual(entry["name"] as? String, "Kandinsky ImageSR 2.0 (8-bit S)")
    XCTAssertEqual(entry["default_scale"] as? Int, 16)
    XCTAssertNil(entry["text_encoder"])
    XCTAssertEqual(
      KandinskySRConversion.customJSONEntry(file: "kandinsky_image_sr_2_0_f16.ckpt")["name"] as? String,
      "Kandinsky ImageSR 2.0")
  }

  func testSourceIsTheOfficialTransformer() {
    XCTAssertEqual(
      KandinskySRConversion.source.url.absoluteString,
      "https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/main/transformer/diffusion_pytorch_model.safetensors?download=true")
    XCTAssertEqual(KandinskySRConversion.source.size, 7_929_931_224)
  }

  private var root: URL!
  private var helpers: URL!
  private var models: URL!
  private var input: URL!
  private let manager = FileManager.default

  /// Stand-in tools that accept only the engine's real options.
  override func setUpWithError() throws {
    root = manager.temporaryDirectory.appendingPathComponent("ksr-\(UUID().uuidString)")
    helpers = root.appendingPathComponent("helpers")
    models = root.appendingPathComponent("models")
    for url in [helpers!, models!] { try manager.createDirectory(at: url, withIntermediateDirectories: true) }
    try script(
      "ModelConverter",
      """
      k=0; while [ $# -gt 0 ]; do case "$1" in --kandinsky-sr) k=1; shift;; -n) n="$2"; shift 2;; -o) o="$2"; shift 2;; -f) f="$2"; shift 2;; *) exit 4;; esac; done
      [ $k = 1 ] && [ -e "$f" ] || exit 3
      echo new > "$o/${n}_f16.ckpt"; echo newdata > "$o/${n}_f16.ckpt-tensordata"
      """)
    try quantizer(fails: false)
    input = root.appendingPathComponent("diffusion_pytorch_model.safetensors")
    try Data([1]).write(to: input)
  }
  override func tearDownWithError() throws { try? manager.removeItem(at: root) }

  private func script(_ name: String, _ body: String) throws {
    let url = helpers.appendingPathComponent(name)
    try ("#!/bin/bash\n" + body).write(to: url, atomically: true, encoding: .utf8)
    try manager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
  }
  private func quantizer(fails: Bool) throws {
    try script(
      "QuantI8x",
      """
      while [ $# -gt 0 ]; do case "$1" in -i) i="$2"; shift 2;; -m) m="$2"; shift 2;; -o) o="$2"; shift 2;; *) exit 4;; esac; done
      [ -e "$i" ] && [ "$m" = "kandinsky_sr" ] || exit 5
      \(fails ? "exit 6" : "echo data > \"$o\"")
      """)
  }
  private func convert(_ precision: Precision) async throws {
    let job = KandinskySRJob(
      modelFile: input, models: models, work: models.appendingPathComponent("_w"), helpers: helpers,
      precision: precision)
    try await WorkRunner().run(KandinskySRConversion.steps(job), work: job.work) { _ in }
  }
  private func text(_ name: String) -> String? {
    try? String(contentsOf: models.appendingPathComponent(name), encoding: .utf8)
  }
  private func registered() throws -> [String] {
    let list = try JSONSerialization.jsonObject(
      with: Data(contentsOf: models.appendingPathComponent("custom.json"))) as? [[String: Any]]
    return list?.compactMap { $0["file"] as? String } ?? []
  }

  private let f16 = "kandinsky_image_sr_2_0_f16.ckpt"
  private let i8x = "kandinsky_image_sr_2_0_i8x.ckpt"

  func testStepsConvertQuantizeAndRegister() async throws {
    try await convert(.eightBitS)
    XCTAssertNotNil(text(i8x))
    // With 8-bit S only, the full-precision intermediate never reaches the models folder.
    XCTAssertNil(text(f16))
    XCTAssertEqual(try registered(), [i8x])
  }

  func testFullPrecisionEndsInTheModelsFolder() async throws {
    try await convert(.both)
    XCTAssertEqual(text(f16), "new\n")
    XCTAssertEqual(text(f16 + "-tensordata"), "newdata\n")
    XCTAssertEqual(try registered(), [f16, i8x])
  }

  func testEightBitRerunLeavesAnEarlierFullModelAloneAlsoAcrossResume() async throws {
    try Data("old".utf8).write(to: models.appendingPathComponent(f16))
    try Data("olddata".utf8).write(to: models.appendingPathComponent(f16 + "-tensordata"))
    try CustomJSON.register([KandinskySRConversion.customJSONEntry(file: f16)], in: models)

    try quantizer(fails: true)
    do {
      try await convert(.eightBitS)
      XCTFail("the quantizer failed")
    } catch {}
    XCTAssertEqual(text(f16), "old")
    try quantizer(fails: false)
    try await convert(.eightBitS)

    XCTAssertEqual(text(f16), "old")
    XCTAssertEqual(text(f16 + "-tensordata"), "olddata")
    XCTAssertNotNil(text(i8x))
    XCTAssertEqual(try registered(), [f16, i8x])
  }
}
