import CoreML
import CryptoKit
import Darwin
import Dispatch
import Foundation

private let headerLimit = 8192
// Each digest covers sorted UTF-8 relative paths, NUL, lowercase SHA256(file), LF.
// build_workers.py embeds the SHA-256 pins for the locally built bundles.

private struct Output {
    let name: String
    let rows: Int
    let columns: Int
    var modelName: String { "_" + name }
    var shape: [Int] { [rows, columns] }
    init(_ name: String, _ rows: Int, _ columns: Int) {
        self.name = name
        self.rows = rows
        self.columns = columns
    }
}

private enum Role: String {
    case det, rec
    var side: Int { self == .det ? 640 : 112 }
    var shape: [Int] { [1, 3, side, side] }
    var imageBytes: Int { 3 * side * side * MemoryLayout<Float>.size }
    var modelKey: String {
        self == .det ? "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91" :
                       "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
    }
    var bundleName: String { self == .det ? "FaceDetector.mlmodelc" : "FaceRecognizer.mlmodelc" }
    var outputs: [Output] {
        switch self {
        case .det:
            // Native ONNX order: scores, bounding boxes, then five landmark pairs.
            return [
                Output("448", 12800, 1), Output("471", 3200, 1), Output("494", 800, 1),
                Output("451", 12800, 4), Output("474", 3200, 4), Output("497", 800, 4),
                Output("454", 12800, 10), Output("477", 3200, 10), Output("500", 800, 10)
            ]
        case .rec:
            return [Output("683", 1, 512)]
        }
    }
}
private enum WorkerError: Error {
    case arguments, socketIO, truncated, invalidTensor, unexpectedModel, unavailableGPU
}
private func log(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

private func digest(_ path: URL) throws -> String {
    let fd = open(path.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
    guard fd >= 0 else { throw WorkerError.unexpectedModel }
    defer { Darwin.close(fd) }
    var info = stat()
    guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG else {
        throw WorkerError.unexpectedModel
    }
    var hash = SHA256()
    var bytes = [UInt8](repeating: 0, count: 1024 * 1024)
    try bytes.withUnsafeMutableBytes { buffer in
        while true {
            let n = Darwin.read(fd, buffer.baseAddress, buffer.count)
            if n == 0 { break }
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else { throw WorkerError.unexpectedModel }
            hash.update(bufferPointer: UnsafeRawBufferPointer(rebasing: buffer[..<n]))
        }
    }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
}


private func verifiedModel(_ role: Role, dataDirectory: URL) throws -> URL {
    guard let exe = Bundle.main.executableURL else { throw WorkerError.unexpectedModel }
    let root = exe.resolvingSymlinksInPath().deletingLastPathComponent()
        .appendingPathComponent("models", isDirectory: true).appendingPathComponent(role.bundleName, isDirectory: true)
    let rootInfo = try root.resourceValues(forKeys: [.isSymbolicLinkKey, .isDirectoryKey])
    guard rootInfo.isSymbolicLink == false, rootInfo.isDirectory == true,
          try digest(dataDirectory.appendingPathComponent(role.rawValue + ".onnx")) == role.modelKey else {
        throw WorkerError.unexpectedModel
    }
    var listingFailed = false
    let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey, .isDirectoryKey]
    guard let entries = FileManager.default.enumerator(at: root, includingPropertiesForKeys: Array(keys),
        options: [.producesRelativePathURLs], errorHandler: { _, _ in listingFailed = true; return false }) else { throw WorkerError.unexpectedModel }
    var names = [String]()
    for case let file as URL in entries {
        let info = try file.resourceValues(forKeys: keys)
        guard info.isSymbolicLink == false else { throw WorkerError.unexpectedModel }
        if info.isDirectory == true { continue }
        guard info.isRegularFile == true else { throw WorkerError.unexpectedModel }
        names.append(file.relativePath)
    }
    guard !listingFailed, !names.isEmpty else { throw WorkerError.unexpectedModel }
    var hash = SHA256()
    for name in names.sorted() {
        let fingerprint = try digest(root.appendingPathComponent(name))
        hash.update(data: Data((name + "\0" + fingerprint + "\n").utf8))
    }
    let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
    guard actual == localBundlePins[role.rawValue] else { throw WorkerError.unexpectedModel }
    return root
}
private func readExactly(_ fd: Int32, _ size: Int, allowEOF: Bool = false) throws -> Data? {
    var data = Data(count: size)
    let filled = try data.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) -> Bool in
        var offset = 0
        while offset < size {
            let n = Darwin.read(fd, buffer.baseAddress!.advanced(by: offset), size - offset)
            if n < 0 && errno == EINTR { continue }
            if n == 0 && allowEOF && offset == 0 { return false }
            guard n > 0 else { throw WorkerError.truncated }
            offset += n
        }
        return true
    }
    return filled ? data : nil
}

private func countBE(_ data: Data) -> Int {
    data.prefix(4).reduce(0) { ($0 << 8) | Int($1) }
}
private func lengthPrefix(_ length: Int) -> Data {
    var length = UInt32(length).bigEndian
    return withUnsafeBytes(of: &length) { Data($0) }
}
private func writeAll(_ fd: Int32, _ data: Data) throws {
    try data.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) in
        var offset = 0
        while offset < buffer.count {
            let n = Darwin.write(fd, buffer.baseAddress!.advanced(by: offset), buffer.count - offset)
            if n < 0 && errno == EINTR { continue }
            guard n > 0 else { throw WorkerError.socketIO }
            offset += n
        }
    }
}


private struct InputDescriptor: Decodable {
    let shape: [Int]
    init(from decoder: Decoder) throws {
        var parts = try decoder.unkeyedContainer()
        guard try parts.decode(String.self) == "input.1", try parts.decode(String.self) == "<f4" else {
            throw WorkerError.invalidTensor
        }
        shape = try parts.decode([Int].self)
        guard parts.isAtEnd else { throw WorkerError.invalidTensor }
    }
}

private func inputArray(_ frame: Data, role: Role) throws -> MLMultiArray {
    let header = countBE(frame)
    guard header > 0, header <= headerLimit, frame.count == 4 + header + role.imageBytes else {
        throw WorkerError.invalidTensor
    }
    let descriptors = try JSONDecoder().decode([InputDescriptor].self, from: frame.subdata(in: 4..<(4 + header)))
    guard descriptors.count == 1, descriptors[0].shape == role.shape else { throw WorkerError.invalidTensor }
    let array = try MLMultiArray(shape: role.shape.map(NSNumber.init(value:)), dataType: .float32)
    try array.withUnsafeMutableBytes { buf, strides in
        let side = role.side
        guard buf.count >= role.imageBytes, strides == [3 * side * side, side * side, side, 1] else {
            throw WorkerError.invalidTensor
        }
        frame.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            buf.baseAddress!.copyMemory(from: raw.baseAddress!.advanced(by: 4 + header), byteCount: role.imageBytes)
        }
    }
    return array
}

private struct OutputEncoder {
    let fields: [Output]
    let header: Data
    let capacity: Int
    init(_ role: Role) throws {
        fields = role.outputs
        let descriptions: [[Any]] = fields.map { [$0.name, "<f4", $0.shape] }
        let json = try JSONSerialization.data(withJSONObject: descriptions)
        var bytes = lengthPrefix(json.count)
        bytes.append(json)
        header = bytes
        capacity = bytes.count + fields.reduce(0) { $0 + $1.rows * $1.columns * 4 }
    }

    func encode(_ predictions: MLFeatureProvider) throws -> Data {
        var response = header
        response.reserveCapacity(capacity)
        for item in fields {
            guard let array = predictions.featureValue(for: item.modelName)?.multiArrayValue,
                  array.dataType == .float32, array.shape.map(\.intValue) == item.shape else {
                throw WorkerError.unexpectedModel
            }
            // Core ML may return non-contiguous storage. The wire format is dense row-major float32.
            try array.withUnsafeMutableBytes { storage, strides in
                guard strides.count == 2,
                      (item.rows == 1 || strides[0] > 0), (item.columns == 1 || strides[1] > 0),
                      strides.allSatisfy({ $0 >= 0 }),
                      (item.rows - 1) * strides[0] + (item.columns - 1) * strides[1] < storage.count / 4,
                      let ptr = storage.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    throw WorkerError.unexpectedModel
                }
                if (item.rows == 1 || strides[0] == item.columns) &&
                   (item.columns == 1 || strides[1] == 1) {
                    response.append(ptr, count: item.rows * item.columns * 4)
                } else {
                    for row in 0..<item.rows {
                        let start = ptr.advanced(by: row * strides[0] * 4)
                        if strides[1] == 1 || item.columns == 1 {
                            response.append(start, count: item.columns * 4)
                        } else {
                            for col in 0..<item.columns {
                                response.append(start.advanced(by: col * strides[1] * 4), count: 4)
                            }
                        }
                    }
                }
            }
        }
        return response
    }
}

private func checkDescription(_ spec: MLModelDescription, role: Role) throws {
    func check(_ descriptions: [String: MLFeatureDescription], _ name: String, _ shape: [Int]) -> Bool {
        guard let constraint = descriptions[name]?.multiArrayConstraint else { return false }
        return constraint.dataType == .float32 && constraint.shape.map(\.intValue) == shape
    }
    let outputs = role.outputs
    guard spec.inputDescriptionsByName.count == 1, check(spec.inputDescriptionsByName, "input_1", role.shape),
          spec.outputDescriptionsByName.count == outputs.count,
          outputs.allSatisfy({ check(spec.outputDescriptionsByName, $0.modelName, $0.shape) }) else {
        throw WorkerError.unexpectedModel
    }
}
private func validateGPUPlan(_ bundle: URL, _ conf: MLModelConfiguration) async throws {
    let plan = try await MLComputePlan.load(contentsOf: bundle, configuration: conf)
    guard case let .program(program) = plan.modelStructure else { throw WorkerError.unexpectedModel }
    var count = 0, heavy = 0
    func visit(_ block: MLModelStructure.Program.Block) {
        for op in block.operations {
            if let usage = plan.deviceUsage(for: op), case .gpu = usage.preferred {
                count += 1
                if let name = op.operatorName.split(separator: ".").last,
                   ["conv", "linear", "matmul"].contains(String(name)) { heavy += 1 }
            }
            for nested in op.blocks { visit(nested) }
        }
    }
    for funcValue in program.functions.values { visit(funcValue.block) }
    guard heavy > 0 else { throw WorkerError.unavailableGPU }
    log("Face native GPU plan: \(count) GPU operations, \(heavy) convolution/linear/matmul")
}


@main private struct FaceWorker {
    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count == 5, let role = Role(rawValue: args[2]), let fd = Int32(args[3]),
              let parent = pid_t(args[4]), fd > 2, parent > 1, getppid() == parent else { throw WorkerError.arguments }
        guard fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 else { throw WorkerError.socketIO }
        defer { Darwin.close(fd) }
        signal(SIGPIPE, SIG_IGN)
        let watch = DispatchSource.makeProcessSource(identifier: parent, eventMask: .exit, queue: .global(qos: .utility))
        watch.setEventHandler { Darwin._exit(0) }
        watch.resume()
        defer { watch.cancel() }
        guard getppid() == parent else { return }
        guard MLComputeDevice.allComputeDevices.contains(where: { if case .gpu = $0 { return true }; return false }) else {
            throw WorkerError.unavailableGPU
        }
        let bundle = try verifiedModel(role, dataDirectory: URL(fileURLWithPath: args[1], isDirectory: true))
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU
        if ProcessInfo.processInfo.environment["FNOS_FACE_VERIFY_GPU_PLAN"] == "1" {
            try await validateGPUPlan(bundle, config)
        }
        let model = try await MLModel.load(contentsOf: bundle, configuration: config)
        try checkDescription(model.modelDescription, role: role)
        let encoder = try OutputEncoder(role)
        while let prefix = try readExactly(fd, 4, allowEOF: true) {
            let length = countBE(prefix)
            guard length > role.imageBytes + 4, length <= role.imageBytes + 4 + headerLimit,
                  let frame = try readExactly(fd, length) else { throw WorkerError.invalidTensor }
            try autoreleasepool {
                let input = try inputArray(frame, role: role)
                let feed = try MLDictionaryFeatureProvider(dictionary: ["input_1": MLFeatureValue(multiArray: input)])
                let prediction = try model.prediction(from: feed)
                let bytes = try encoder.encode(prediction)
                try writeAll(fd, lengthPrefix(bytes.count))
                try writeAll(fd, bytes)
            }
        }
    }
    static func main() async {
        do { try await run() }
        catch {
            let summary = (error as? WorkerError).map { String(describing: $0) } ?? "model or tensor decoding failed"
            log("Face native inference stopped: \(summary)")
            Darwin.exit(1)
        }
    }
}
