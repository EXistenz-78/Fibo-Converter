import XCTest

@testable import FiboCore

final class H3ConversionTests: XCTestCase {
  /// The engine decodes custom.json strictly: without these keys it drops the entry without a word.
  func testTheEntryHasTheKeysTheEngineRequires() throws {
    let entry = try H3Conversion.entry(name: "n", file: "f.ckpt")
    XCTAssertEqual(entry["name"] as? String, "n")
    XCTAssertEqual(entry["file"] as? String, "f.ckpt")
    XCTAssertEqual(entry["version"] as? String, "minimax_h3_image")
    XCTAssertEqual(entry["prefix"] as? String, "")
    XCTAssertNotNil(entry["default_scale"] as? Int)
    XCTAssertEqual(entry["upcast_attention"] as? Bool, false)
  }
}
