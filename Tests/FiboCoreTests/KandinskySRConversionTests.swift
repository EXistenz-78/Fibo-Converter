import XCTest

@testable import FiboCore

final class KandinskySRConversionTests: XCTestCase {
  func testCustomJSONEntryNamesFamilyAutoencoderAndFile() {
    let entry = KandinskySRConversion.customJSONEntry(file: "kandinsky_image_sr_2_0_i8x.ckpt")
    XCTAssertEqual(entry["version"] as? String, "kandinsky_sr")
    XCTAssertEqual(entry["modifier"] as? String, "inpainting")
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

  /// Stand-in tools that accept only the engine's real options.
  func testStepsConvertQuantizeAndRegister() async throws {
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appendingPathComponent("ksr-\(UUID().uuidString)")
    defer { try? manager.removeItem(at: root) }
    let helpers = root.appendingPathComponent("helpers")
    let models = root.appendingPathComponent("models")
    for url in [helpers, models] { try manager.createDirectory(at: url, withIntermediateDirectories: true) }
    func script(_ name: String, _ body: String) throws {
      let url = helpers.appendingPathComponent(name)
      try ("#!/bin/bash\n" + body).write(to: url, atomically: true, encoding: .utf8)
      try manager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    }
    try script(
      "ModelConverter",
      """
      k=0; while [ $# -gt 0 ]; do case "$1" in --kandinsky-sr) k=1; shift;; -n) n="$2"; shift 2;; -o) o="$2"; shift 2;; -f) f="$2"; shift 2;; *) exit 4;; esac; done
      [ $k = 1 ] && [ -e "$f" ] || exit 3
      echo data > "$o/${n}_f16.ckpt"; echo data > "$o/${n}_f16.ckpt-tensordata"
      """)
    try script(
      "QuantI8x",
      """
      while [ $# -gt 0 ]; do case "$1" in -i) i="$2"; shift 2;; -m) m="$2"; shift 2;; -o) o="$2"; shift 2;; *) exit 4;; esac; done
      [ -e "$i" ] && [ "$m" = "kandinsky_sr" ] || exit 5
      echo data > "$o"
      """)
    let input = root.appendingPathComponent("diffusion_pytorch_model.safetensors")
    try Data([1]).write(to: input)
    let job = KandinskySRJob(
      modelFile: input, models: models, work: models.appendingPathComponent("_w"), helpers: helpers,
      precision: .eightBitS)
    try await WorkRunner().run(KandinskySRConversion.steps(job), work: job.work) { _ in }

    XCTAssertTrue(manager.fileExists(atPath: models.appendingPathComponent("kandinsky_image_sr_2_0_i8x.ckpt").path))
    // With 8-bit S only, the full-precision intermediate leaves the models folder.
    XCTAssertFalse(manager.fileExists(atPath: models.appendingPathComponent("kandinsky_image_sr_2_0_f16.ckpt").path))
    let list = try JSONSerialization.jsonObject(
      with: Data(contentsOf: models.appendingPathComponent("custom.json"))) as? [[String: Any]]
    XCTAssertEqual(list?.compactMap { $0["file"] as? String }, ["kandinsky_image_sr_2_0_i8x.ckpt"])
  }
}
