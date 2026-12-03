import Foundation

extension Process {
  /// Runs the tool, hands over everything it prints (both streams) and returns its exit status. It returns
  /// only once the pipe is read to its end: what a tool prints last would otherwise be lost.
  func runReadingOutput(_ onChunk: @escaping @Sendable (String) -> Void) async throws -> Int32 {
    let pipe = Pipe()
    standardOutput = pipe
    standardError = pipe
    let end = DispatchSemaphore(value: 0)
    pipe.fileHandleForReading.readabilityHandler = { handle in
      let data = handle.availableData
      guard !data.isEmpty else {
        handle.readabilityHandler = nil
        end.signal()
        return
      }
      onChunk(String(decoding: data, as: UTF8.self))
    }
    defer { pipe.fileHandleForReading.readabilityHandler = nil }
    return try await withCheckedThrowingContinuation { continuation in
      terminationHandler = { finished in
        // A child the tool left running can hold the pipe open: do not wait for it for ever.
        _ = end.wait(timeout: .now() + 2)
        continuation.resume(returning: finished.terminationStatus)
      }
      do { try run() } catch { continuation.resume(throwing: error) }
    }
  }
}
