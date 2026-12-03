import XCTest

@testable import FiboCore

final class ProcessOutputTests: XCTestCase {
  private var root: URL!
  override func setUpWithError() throws {
    root = FileManager.default.temporaryDirectory.appendingPathComponent("out-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  }
  override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

  private func tool(_ body: String) throws -> URL {
    let url = root.appendingPathComponent("tool")
    try ("#!/bin/bash\n" + body).write(to: url, atomically: true, encoding: .utf8)
    try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    return url
  }
  private func output(of tool: URL) async throws -> String {
    let result = Box()
    let step = WorkStep("run", "Run") { context in result.value = try await context.exec(tool, []) }
    try await WorkRunner().run([step], work: root.appendingPathComponent(UUID().uuidString)) { _ in }
    return result.value
  }

  /// Specifications and error messages are the last thing a tool prints.
  func testEveryLinePrintedBeforeTheExitIsKept() async throws {
    let tool = try tool("seq 20000; echo LAST")
    for _ in 0..<30 {
      let text = try await output(of: tool)
      XCTAssertTrue(text.hasPrefix("1\n"))
      guard text.hasSuffix("20000\nLAST\n") else { return XCTFail("lost the end: …\(text.suffix(40))") }
    }
  }

  func testAChildThatKeepsThePipeOpenDoesNotHangTheRun() async throws {
    let tool = try tool("echo done; sleep 20 &")
    let start = Date()
    let text = try await output(of: tool)
    XCTAssertEqual(text, "done\n")
    XCTAssertLessThan(Date().timeIntervalSince(start), 10)
  }
}

private final class Box: @unchecked Sendable { var value = "" }
