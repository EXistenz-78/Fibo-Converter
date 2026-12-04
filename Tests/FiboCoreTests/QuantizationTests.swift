import XCTest

@testable import FiboCore

final class QuantizationTests: XCTestCase {
  private var folder: URL!
  private let manager = FileManager.default

  override func setUpWithError() throws {
    folder = manager.temporaryDirectory.appendingPathComponent("quant-\(UUID().uuidString)")
    try manager.createDirectory(at: folder, withIntermediateDirectories: true)
  }
  override func tearDownWithError() throws { try? manager.removeItem(at: folder) }

  private func listing(_ models: [(String, [String], [String])]) throws -> Data {
    try JSONSerialization.data(
      withJSONObject: models.map { file, codecs, formats in
        [
          "file": file, "name": "Engine \(file)", "version": "flux2_9b", "codecs": codecs,
          "formats": formats, "specification": ["file": file, "version": "flux2_9b"],
        ] as [String: Any]
      })
  }
  private let all = ["i8x", "q8p", "q6p"]

  func testOutputNameReplacesThePrecisionSuffix() {
    XCTAssertEqual(Quantization.outputName(for: "a_bf16_dt8_f16.ckpt", format: .q6p), "a_bf16_dt8_q6p.ckpt")
    XCTAssertEqual(Quantization.outputName(for: "a_bf16.ckpt", format: .i8x), "a_i8x.ckpt")
    XCTAssertEqual(Quantization.outputName(for: "a.ckpt", format: .q8p), "a_q8p.ckpt")
  }

  func testOnlyTriedPairsAreVerified() {
    for version in ["fibo2", "ming_image", "kandinsky_sr", "moss_image"] {
      XCTAssertTrue(Quantization.isVerified(version: version, format: .i8x))
    }
    XCTAssertFalse(Quantization.isVerified(version: "fibo2", format: .q6p))
    XCTAssertFalse(Quantization.isVerified(version: "flux2_9b", format: .i8x))
  }

  func testRowStatuses() throws {
    for file in ["a.ckpt", "b.ckpt", "c.ckpt", "d.ckpt"] {
      try Data([1]).write(to: folder.appendingPathComponent(file))
    }
    let custom = try JSONSerialization.data(withJSONObject: [
      ["file": "gone.ckpt", "name": "Gone", "version": "z_image"],
      ["file": "d.ckpt", "name": "Dropped", "version": "z_image"],
    ])
    let rows = try Quantization.rows(
      listing: listing([("b.ckpt", ["i8x"], all), ("c.ckpt", [], []), ("a.ckpt", [], all)]),
      customJSON: custom, folder: folder)
    let status = Dictionary(uniqueKeysWithValues: rows.map { ($0.file, $0.status) })
    XCTAssertEqual(rows.first?.file, "a.ckpt")
    XCTAssertEqual(status["a.ckpt"], .unquantized)
    XCTAssertEqual(status["b.ckpt"], .quantized(["i8x"]))
    XCTAssertEqual(status["c.ckpt"], .unsupported("This family cannot be quantized."))
    XCTAssertEqual(status["gone.ckpt"], .missing)
    XCTAssertEqual(status["d.ckpt"], .unsupported("The engine does not read this custom.json entry."))
    XCTAssertEqual(rows.first?.formats, [.i8x, .q8p, .q6p])
    XCTAssertEqual(rows.first { $0.file == "b.ckpt" }?.formats, [])
  }

  func testBytesIncludeTensordataAndNameComesFromCustomJSON() throws {
    try Data([1, 2]).write(to: folder.appendingPathComponent("a.ckpt"))
    try Data([1, 2, 3]).write(to: folder.appendingPathComponent("a.ckpt-tensordata"))
    let custom = try JSONSerialization.data(withJSONObject: [["file": "a.ckpt", "name": "Mine", "own": 1]])
    let row = try XCTUnwrap(
      Quantization.rows(listing: listing([("a.ckpt", [], all)]), customJSON: custom, folder: folder).first)
    XCTAssertEqual(row.bytes, 5)
    XCTAssertEqual(row.name, "Mine")
    // The custom.json entry, not the engine's rewrite of it, is what the copy starts from.
    let entry = try JSONSerialization.jsonObject(with: row.specification) as? [String: Any]
    XCTAssertEqual(entry?["own"] as? Int, 1)
  }

  func testUnreadableCustomJSONThrows() throws {
    XCTAssertThrowsError(
      try Quantization.rows(listing: listing([]), customJSON: Data("{".utf8), folder: folder))
  }
}

final class QuantizationStepsTests: XCTestCase {
  private var root: URL!
  private var helpers: URL!
  private var models: URL!
  private let manager = FileManager.default

  override func setUpWithError() throws {
    root = manager.temporaryDirectory.appendingPathComponent("qsteps-\(UUID().uuidString)")
    helpers = root.appendingPathComponent("helpers")
    models = root.appendingPathComponent("models")
    for url in [helpers!, models!] { try manager.createDirectory(at: url, withIntermediateDirectories: true) }
    try Data("original".utf8).write(to: models.appendingPathComponent("m_f16.ckpt"))
    try quantizer("echo \"$args\" > \"$o\"")
  }
  override func tearDownWithError() throws { try? manager.removeItem(at: root) }

  /// A stand-in tool that accepts only the real options.
  private func quantizer(_ body: String) throws {
    let url = helpers.appendingPathComponent("QuantI8x")
    let parse = """
      #!/bin/bash
      args="$*"
      while [ $# -gt 0 ]; do case "$1" in -i) i="$2"; shift 2;; -m) m="$2"; shift 2;; -o) o="$2"; shift 2;; --format) f="$2"; shift 2;; *) exit 4;; esac; done
      [ -e "$i" ] || exit 5

      """
    try (parse + body).write(to: url, atomically: true, encoding: .utf8)
    try manager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
  }
  private func job(overwrite: Bool = false, freeBytes: Int64? = nil) throws -> QuantizeJob {
    let entry: [String: Any] = [
      "file": "m_f16.ckpt", "name": "M", "version": "z_image", "autoencoder": "vae.ckpt",
    ]
    let row = QuantRow(
      file: "m_f16.ckpt", name: "M", version: "z_image", bytes: 8, status: .unquantized,
      formats: QuantFormat.allCases, specification: try JSONSerialization.data(withJSONObject: entry))
    return QuantizeJob(
      row: row, format: .q6p, models: models, work: models.appendingPathComponent("_w"),
      helpers: helpers, overwrite: overwrite, freeBytes: freeBytes)
  }
  private func run(_ job: QuantizeJob, _ runner: WorkRunner = WorkRunner()) async throws {
    try await runner.run(Quantization.steps(job), work: job.work) { _ in }
  }
  private func text(_ name: String) -> String? {
    try? String(contentsOf: models.appendingPathComponent(name), encoding: .utf8)
  }
  private func exists(_ name: String) -> Bool {
    manager.fileExists(atPath: models.appendingPathComponent(name).path)
  }
  private func assertFails(_ job: QuantizeJob, line: UInt = #line) async {
    do {
      try await run(job)
      XCTFail("expected a failure", line: line)
    } catch {}
  }

  func testEntryCopiesSpecificationWithNewFileAndName() throws {
    let entry = try Quantization.customJSONEntry(for: job())
    XCTAssertEqual(entry["file"] as? String, "m_q6p.ckpt")
    XCTAssertEqual(entry["name"] as? String, "M (q6p)")
    XCTAssertEqual(entry["version"] as? String, "z_image")
    XCTAssertEqual(entry["autoencoder"] as? String, "vae.ckpt")
  }

  /// Krea 2 names its own file as `clip_encoder`: the copy must not keep needing the original.
  func testEntryReferencesToTheSourceFileFollowTheNewFile() throws {
    var job = try job()
    job.row.specification = try JSONSerialization.data(withJSONObject: [
      "file": "m_f16.ckpt", "clip_encoder": "m_f16.ckpt", "text_encoder": "te.ckpt",
      "stage_models": ["m_f16.ckpt", "other.ckpt"], "nested": ["encoder": "m_f16.ckpt", "scale": 16],
    ])
    let entry = try Quantization.customJSONEntry(for: job)
    XCTAssertEqual(entry["clip_encoder"] as? String, "m_q6p.ckpt")
    XCTAssertEqual(entry["text_encoder"] as? String, "te.ckpt")
    XCTAssertEqual(entry["stage_models"] as? [String], ["m_q6p.ckpt", "other.ckpt"])
    XCTAssertEqual((entry["nested"] as? [String: Any])?["encoder"] as? String, "m_q6p.ckpt")
    XCTAssertEqual((entry["nested"] as? [String: Any])?["scale"] as? Int, 16)
  }

  func testRunsQuantizerOnPartialThenRenamesAndRegisters() async throws {
    try await run(job())
    let arguments = try XCTUnwrap(text("m_q6p.ckpt"))
    XCTAssertTrue(arguments.contains("m_f16.ckpt -m z_image -o "))
    XCTAssertTrue(arguments.contains("m_q6p.ckpt.partial --format q6p"))
    XCTAssertFalse(exists("m_q6p.ckpt.partial"))
    XCTAssertEqual(text("m_f16.ckpt"), "original")
    XCTAssertTrue(try XCTUnwrap(text("custom.json")).contains("m_q6p.ckpt"))
  }

  func testFailureRemovesPartialAndLeavesCustomJSON() async throws {
    try Data("[]".utf8).write(to: models.appendingPathComponent("custom.json"))
    try quantizer("echo half > \"$o\"; exit 6")
    await assertFails(try job())
    XCTAssertFalse(exists("m_q6p.ckpt.partial"))
    XCTAssertFalse(exists("m_q6p.ckpt"))
    XCTAssertEqual(text("custom.json"), "[]")
  }

  func testCancellationRemovesPartial() async throws {
    try quantizer("echo half > \"$o\"; exec sleep 30")
    let runner = WorkRunner()
    let job = try job()
    let task = Task { try await self.run(job, runner) }
    while !exists("m_q6p.ckpt.partial") { try await Task.sleep(nanoseconds: 20_000_000) }
    runner.cancel()
    do {
      try await task.value
      XCTFail("expected cancellation")
    } catch {}
    XCTAssertFalse(exists("m_q6p.ckpt.partial"))
    XCTAssertFalse(exists("custom.json"))
  }

  func testExistingOutputNeedsOverwrite() async throws {
    try Data("old".utf8).write(to: models.appendingPathComponent("m_q6p.ckpt"))
    await assertFails(try job())
    XCTAssertEqual(text("m_q6p.ckpt"), "old")
    try await run(job(overwrite: true))
    XCTAssertNotEqual(text("m_q6p.ckpt"), "old")
  }

  func testInsufficientSpaceThrows() async throws {
    await assertFails(try job(freeBytes: 7))
    XCTAssertFalse(exists("m_q6p.ckpt"))
  }

  func testSecondRunQuantizesAgain() async throws {
    try await run(job())
    try manager.removeItem(at: models.appendingPathComponent("m_q6p.ckpt"))
    try await run(job())
    XCTAssertTrue(exists("m_q6p.ckpt"))
  }
}

final class QuantizationListTests: XCTestCase {
  func testListReadsStandardOutputOnlyAndReportsFailures() async throws {
    let helpers = FileManager.default.temporaryDirectory.appendingPathComponent("qlist-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: helpers, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: helpers) }
    let tool = helpers.appendingPathComponent("QuantI8x")
    func script(_ body: String) throws {
      try ("#!/bin/bash\n[ \"$1\" = --list ] || exit 4\n" + body).write(to: tool, atomically: true, encoding: .utf8)
      try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: tool.path)
    }
    // More than a pipe holds, so a reader that waits for the exit first would hang.
    try script("echo warning >&2; head -c 300000 /dev/zero | tr '\\0' ' '; echo '[]'")
    let data = try await Quantization.list(models: helpers, helpers: helpers)
    XCTAssertEqual(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines), "[]")
    try script("echo boom >&2; exit 3")
    do {
      _ = try await Quantization.list(models: helpers, helpers: helpers)
      XCTFail("expected a failure")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("boom"))
    }
  }
}
