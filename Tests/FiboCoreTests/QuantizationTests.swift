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
    for version in ["fibo2", "ming_image", "kandinsky_sr"] {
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
