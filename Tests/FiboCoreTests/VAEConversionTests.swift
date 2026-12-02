import XCTest

@testable import FiboCore

final class VAEConversionTests: XCTestCase {
  var root: URL!
  var helpers: URL!
  var models: URL!

  override func setUpWithError() throws {
    root = FileManager.default.temporaryDirectory.appendingPathComponent("vae-\(UUID().uuidString)")
    helpers = root.appendingPathComponent("helpers")
    models = root.appendingPathComponent("models")
    for url in [helpers!, models!] { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true) }
  }
  override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

  /// A safetensors file with these tensors, each of two bytes (the header is all the check reads).
  private func file(_ name: String, _ tensors: [String: [Int]]) throws -> URL {
    var header = [String: Any]()
    var offset = 0
    for (tensor, shape) in tensors {
      header[tensor] = ["dtype": "F16", "shape": shape, "data_offsets": [offset, offset + 2]] as [String: Any]
      offset += 2
    }
    let json = try JSONSerialization.data(withJSONObject: header)
    var length = UInt64(json.count).littleEndian
    var data = Data(bytes: &length, count: 8)
    data.append(json)
    data.append(Data(count: offset))
    let url = root.appendingPathComponent(name)
    try data.write(to: url)
    return url
  }

  private func h3() throws -> URL {
    try file(
      "h3.safetensors", ["decoder.register_tokens": [1, 4], "encoder.down.0.block.0.norm1.weight": [128]])
  }
  private func qwen() throws -> URL {
    try file(
      "qwen.safetensors",
      ["decoder.upsamples.0.upsamples.0.residual.2.weight": [4], "conv2.weight": [64, 64, 1, 1, 1]])
  }

  private func flux2(_ name: String = "flux2.safetensors", diffusers: Bool = true) throws -> URL {
    try file(
      name,
      diffusers
        ? ["decoder.conv_in.weight": [512, 32, 3, 3], "decoder.mid_block.resnets.0.norm1.weight": [512]]
        : ["decoder.conv_in.weight": [512, 32, 3, 3], "decoder.mid.block_1.norm1.weight": [512]])
  }
  private func qwenImage(inputs: Int = 3) throws -> URL {
    try file(
      "qwen_image_\(inputs).safetensors",
      [
        "decoder.upsamples.0.residual.2.weight": [4], "conv2.weight": [16, 16, 1, 1, 1],
        "encoder.conv1.weight": [96, inputs, 3, 3, 3],
      ])
  }

  func testFlux2AndQwenImageFilesAreRecognised() throws {
    XCTAssertNil(VAEConversion.problem(input: try flux2(), family: .flux2, name: "a", models: models))
    XCTAssertNil(
      VAEConversion.problem(input: try flux2("bfl.safetensors", diffusers: false), family: .flux2, name: "a", models: models))
    XCTAssertNil(VAEConversion.problem(input: try qwenImage(), family: .qwenImage, name: "a", models: models))
    // Ming-Image's VAE has the same names, with four channels.
    XCTAssertNotNil(VAEConversion.problem(input: try qwenImage(inputs: 4), family: .qwenImage, name: "a", models: models))
    for family in [VAEFamily.h3Image, .qwenImage21, .qwenImage] {
      XCTAssertNotNil(VAEConversion.problem(input: try flux2(), family: family, name: "a", models: models))
    }
    XCTAssertNotNil(VAEConversion.problem(input: try qwenImage(), family: .qwenImage21, name: "a", models: models))
    XCTAssertNotNil(VAEConversion.problem(input: try qwen(), family: .qwenImage, name: "a", models: models))
    XCTAssertEqual(VAEFamily.flux2.flag, "--flux-2-vae")
    XCTAssertEqual(VAEFamily.qwenImage.flag, "--qwen-image-vae")
  }

  private func stub(_ body: String) throws {
    let url = helpers.appendingPathComponent("ModelConverter")
    try ("#!/bin/bash\n" + body).write(to: url, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
  }
  private let writes = """
    while [ $# -gt 0 ]; do case "$1" in -n) n="$2"; shift 2;; -o) o="$2"; shift 2;; -f) f="$2"; shift 2;; --*) flag="$1"; shift;; *) shift;; esac; done
    [ -e "$f" ] || exit 3
    echo "$flag" > "$o/${n}_f16.ckpt"; echo data > "$o/${n}_f16.ckpt-tensordata"
    """

  private func job(_ family: VAEFamily, name: String = "My VAE") throws -> VAEJob {
    VAEJob(
      input: family == .h3Image ? try h3() : try qwen(), name: name, family: family, models: models,
      work: models.appendingPathComponent("_vae-work"), helpers: helpers)
  }

  func testTheFileNameIsSafeAndEndsAsAVAE() {
    XCTAssertEqual(VAEConversion.fileName(for: "Texture Fix/è"), "texture_fix___vae_f16.ckpt")
    XCTAssertEqual(VAEConversion.fileName(for: " x_vae "), "x_vae_f16.ckpt")
    XCTAssertEqual(VAEConversion.fileName(for: "x_vae_f16.ckpt"), "x_vae_f16.ckpt")
    XCTAssertEqual(VAEConversion.fileName(for: "../Ostris-1.0"), "_ostris-1.0_vae_f16.ckpt")
    XCTAssertEqual(VAEConversion.fileName(for: ".hidden"), "hidden_vae_f16.ckpt")
    XCTAssertLessThanOrEqual(VAEConversion.fileName(for: String(repeating: "a", count: 400))!.utf8.count, 200)
    XCTAssertNil(VAEConversion.fileName(for: "  "))
    XCTAssertNil(VAEConversion.fileName(for: "/_."))
  }

  func testAGoodFileOfItsFamilyHasNoProblem() throws {
    XCTAssertNil(VAEConversion.problem(input: try h3(), family: .h3Image, name: "a", models: models))
    XCTAssertNil(VAEConversion.problem(input: try qwen(), family: .qwenImage21, name: "a", models: models))
  }

  func testAWrongFileIsRefused() throws {
    let wrongWay = VAEConversion.problem(input: try h3(), family: .qwenImage21, name: "a", models: models)
    XCTAssertTrue(wrongWay?.contains("Qwen Image 2.1") == true)
    XCTAssertNotNil(VAEConversion.problem(input: try qwen(), family: .h3Image, name: "a", models: models))
    let junk = root.appendingPathComponent("junk.safetensors")
    try Data("hello".utf8).write(to: junk)
    XCTAssertNotNil(VAEConversion.problem(input: junk, family: .h3Image, name: "a", models: models))
    XCTAssertNotNil(
      VAEConversion.problem(input: root.appendingPathComponent("none"), family: .h3Image, name: "a", models: models))
  }

  func testATakenOrOfficialNameIsRefused() throws {
    try Data([1]).write(to: models.appendingPathComponent("a_vae_f16.ckpt"))
    XCTAssertNotNil(VAEConversion.problem(input: try h3(), family: .h3Image, name: "A", models: models))
    for official in ["minimax_h3_image", "qwen_image_2.1_vae", "Qwen_Image_2.1", "flux_2", "seedvr2", "SDXL", "qwen_image_layered", "ltx_2_audio_video", "ltx_2.3_audio_video", "minimax_h3", "anything_v3"] {
      XCTAssertNotNil(VAEConversion.problem(input: try h3(), family: .h3Image, name: official, models: models), official)
    }
    XCTAssertNotNil(VAEConversion.problem(input: try h3(), family: .h3Image, name: " ", models: models))
  }

  func testALeftoverDataFileOfThatNameIsRefused() throws {
    try Data([1]).write(to: models.appendingPathComponent("a_vae_f16.ckpt-tensordata"))
    XCTAssertNotNil(VAEConversion.problem(input: try h3(), family: .h3Image, name: "A", models: models))
  }

  func testTheResultArrivesWithTheChosenName() async throws {
    try stub(writes)
    for (family, flag, name) in [(VAEFamily.h3Image, "--h3-image-vae", "one"), (.qwenImage21, "--qwen-image-2-1-vae", "two")] {
      let job = try job(family, name: name)
      try await WorkRunner().run(VAEConversion.steps(job), work: job.work) { _ in }
      let result = models.appendingPathComponent("\(name)_vae_f16.ckpt")
      XCTAssertEqual(try String(contentsOf: result, encoding: .utf8), flag + "\n")
      XCTAssertTrue(FileManager.default.fileExists(atPath: result.path + "-tensordata"))
    }
    XCTAssertFalse(FileManager.default.fileExists(atPath: models.appendingPathComponent("custom.json").path))
  }

  func testAFailureLeavesNothingInTheModelsFolder() async throws {
    try stub(writes + "\nexit 1")
    let job = try job(.h3Image)
    do {
      try await WorkRunner().run(VAEConversion.steps(job), work: job.work) { _ in }
      XCTFail()
    } catch {}
    XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: models.path), ["_vae-work"])
    // Again, with a working tool: the leftovers of the failed run do not get in the way.
    try stub(writes)
    try await WorkRunner().run(VAEConversion.steps(job), work: job.work) { _ in }
    // The work folder is the runner's to remove (`RunController`, after a success).
    XCTAssertEqual(
      Set(try FileManager.default.contentsOfDirectory(atPath: models.path)),
      ["my_vae_f16.ckpt", "my_vae_f16.ckpt-tensordata", "_vae-work"])
  }

  func testAFileThatAppearedMeanwhileIsNotOverwritten() async throws {
    let target = models.appendingPathComponent("my_vae_f16.ckpt")
    try stub(writes + "\necho mine > '\(target.path)'")
    let job = try job(.h3Image)
    do {
      try await WorkRunner().run(VAEConversion.steps(job), work: job.work) { _ in }
      XCTFail()
    } catch {}
    XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "mine\n")
    XCTAssertFalse(FileManager.default.fileExists(atPath: target.path + "-tensordata"))
  }
}

/// A VAE conversion with the real tool. Skipped unless VAE_REAL_INPUT (a safetensors file), VAE_REAL_FAMILY (a `VAEFamily` raw value), VAE_REAL_HELPERS (the folder with ModelConverter), VAE_REAL_NAME and VAE_REAL_MODELS (the folder to put it in)
/// are set.
final class VAERealConversionTests: XCTestCase {
  func testRealConversion() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let input = env["VAE_REAL_INPUT"], let family = env["VAE_REAL_FAMILY"], let helpers = env["VAE_REAL_HELPERS"],
      let name = env["VAE_REAL_NAME"], let models = env["VAE_REAL_MODELS"]
    else { throw XCTSkip("Set VAE_REAL_INPUT, VAE_REAL_FAMILY, VAE_REAL_HELPERS, VAE_REAL_NAME and VAE_REAL_MODELS.") }
    let folder = URL(fileURLWithPath: models)
    let job = VAEJob(
      input: URL(fileURLWithPath: input), name: name, family: try XCTUnwrap(VAEFamily(rawValue: family)), models: folder,
      work: folder.appendingPathComponent("_vae-work"), helpers: URL(fileURLWithPath: helpers))
    try await WorkRunner().run(VAEConversion.steps(job), work: job.work) { event in print(event) }
    try? FileManager.default.removeItem(at: job.work)
  }
}
