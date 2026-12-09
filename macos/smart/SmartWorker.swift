import Accelerate
import CoreML
import CryptoKit
import Darwin
import Dispatch
import Foundation

private let modelKey = "73a177536d297a3e3767ee1cd55f4ab9045bd0c2a4ac9a584fb77eaf3b7e1988"
private let projection = "_itc_vl_image_proj_fc_MatMul_output_0"
private let imageShape = [1, 3, 224, 224]
private let imageBytes = 3 * 224 * 224 * MemoryLayout<Float>.size
private let vectorCount = 768
private let headerLimit = 8192
// build_workers.py embeds the full file manifest of the locally compiled model.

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

private func verifiedBundle(in directory: URL) throws -> URL {
    guard let executable = Bundle.main.executableURL else { throw WorkerError.unexpectedModel }
    let root = executable.resolvingSymlinksInPath().deletingLastPathComponent()
        .appendingPathComponent("SmartImage.mlmodelc", isDirectory: true)
    guard try digest(directory.appendingPathComponent("img2vec.onnx")) == modelKey,
          let entries = FileManager.default.enumerator(at: root,
              includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .isDirectoryKey],
              options: [.producesRelativePathURLs])
    else { throw WorkerError.unexpectedModel }
    var actual = Set<String>()
    for case let url as URL in entries {
        let attrs = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .isDirectoryKey])
        guard attrs.isSymbolicLink != true else { throw WorkerError.unexpectedModel }
        if attrs.isDirectory == true { continue }
        guard attrs.isRegularFile == true else { throw WorkerError.unexpectedModel }
        actual.insert(url.relativePath)
    }
    guard actual == Set(localModelFiles.keys) else { throw WorkerError.unexpectedModel }
    for (name, expected) in localModelFiles {
        guard try digest(root.appendingPathComponent(name)) == expected else {
            throw WorkerError.unexpectedModel
        }
    }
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

private struct ImageDescriptor: Decodable {
    init(from decoder: Decoder) throws {
        var parts = try decoder.unkeyedContainer()
        let name = try parts.decode(String.self)
        let type = try parts.decode(String.self)
        let shape = try parts.decode([Int].self)
        guard name == "image", type == "<f4", shape == imageShape, parts.isAtEnd else {
            throw WorkerError.invalidTensor
        }
    }
}

private func inputArray(_ frame: Data) throws -> MLMultiArray {
    let header = countBE(frame)
    guard header > 0, header <= headerLimit, frame.count == 4 + header + imageBytes else {
        throw WorkerError.invalidTensor
    }
    let descriptors = try JSONDecoder().decode([ImageDescriptor].self, from: frame.subdata(in: 4..<(4 + header)))
    guard descriptors.count == 1 else { throw WorkerError.invalidTensor }
    let array = try MLMultiArray(shape: imageShape.map(NSNumber.init(value:)), dataType: .float32)
    try array.withUnsafeMutableBytes { buffer, strides in
        guard strides == [3 * 224 * 224, 224 * 224, 224, 1], buffer.count >= imageBytes else {
            throw WorkerError.invalidTensor
        }
        frame.withUnsafeBytes { (source: UnsafeRawBufferPointer) in
            buffer.baseAddress!.copyMemory(from: source.baseAddress!.advanced(by: 4 + header), byteCount: imageBytes)
        }
    }
    return array
}

private func normalizedFrame(_ array: MLMultiArray) throws -> Data {
    guard array.shape.map(\.intValue) == [1, vectorCount], array.dataType == .float32,
          let step = array.strides.last?.intValue, step > 0 else { throw WorkerError.unexpectedModel }
    var normalized = [Float](repeating: 0, count: vectorCount)
    try array.withUnsafeBufferPointer(ofType: Float.self) { raw in
        guard let x = raw.baseAddress, (vectorCount - 1) * step < raw.count else {
            throw WorkerError.unexpectedModel
        }
        var norm: Float = 0
        vDSP_svesq(x, vDSP_Stride(step), &norm, vDSP_Length(vectorCount))
        norm = sqrtf(norm)
        guard norm.isFinite && norm > 0 else { throw WorkerError.invalidTensor }
        // Exact final ONNX ReduceL2(axis=-1, keepdims=1) and Div(x, norm).
        vDSP_vsdiv(x, vDSP_Stride(step), &norm, &normalized, 1, vDSP_Length(vectorCount))
    }
    guard normalized.allSatisfy(\.isFinite) else { throw WorkerError.invalidTensor }
    let desc = Data(#"[["image_features","<f4",[1,768]]]"#.utf8)
    var body = lengthPrefix(desc.count)
    body.append(desc)
    normalized.withUnsafeBytes { body.append(contentsOf: $0) }
    return body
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
    log("Smart native GPU plan: \(count) GPU operations, \(heavy) convolution/linear/matmul")
}

private func checkDescription(_ model: MLModel) throws {
    let spec = model.modelDescription
    for (fields, name, shape) in [(spec.inputDescriptionsByName, "image", imageShape),
                                 (spec.outputDescriptionsByName, projection, [1, vectorCount])] {
        guard fields.count == 1, let array = fields[name]?.multiArrayConstraint,
              array.dataType == .float32, array.shape.map(\.intValue) == shape else {
            throw WorkerError.unexpectedModel
        }
    }
}

@main private struct SmartWorker {
    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count == 4, let fd = Int32(args[2]), let parent = pid_t(args[3]),
              fd > 2, parent > 1, getppid() == parent else { throw WorkerError.arguments }
        guard fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 else { throw WorkerError.socketIO }
        defer { Darwin.close(fd) }
        signal(SIGPIPE, SIG_IGN)
        let exitWatch = DispatchSource.makeProcessSource(identifier: parent, eventMask: .exit,
                                                          queue: .global(qos: .utility))
        exitWatch.setEventHandler { Darwin._exit(0) }
        exitWatch.resume()
        defer { exitWatch.cancel() }
        guard getppid() == parent else { return }
        guard MLComputeDevice.allComputeDevices.contains(where: {
            if case .gpu = $0 { return true }
            return false
        }) else { throw WorkerError.unavailableGPU }

        let bundle = try verifiedBundle(in: URL(fileURLWithPath: args[1], isDirectory: true))
        let conf = MLModelConfiguration()
        conf.computeUnits = .cpuAndGPU
        if ProcessInfo.processInfo.environment["FNOS_SMART_VERIFY_GPU_PLAN"] == "1" {
            try await validateGPUPlan(bundle, conf)
        }
        let model = try await MLModel.load(contentsOf: bundle, configuration: conf)
        try checkDescription(model)
        while let prefix = try readExactly(fd, 4, allowEOF: true) {
            let length = countBE(prefix)
            guard length > imageBytes + 4, length <= imageBytes + 4 + headerLimit,
                  let frame = try readExactly(fd, length) else { throw WorkerError.invalidTensor }
            try autoreleasepool {
                let input = try inputArray(frame)
                let features = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: input)])
                let output = try model.prediction(from: features)
                guard let projectionArray = output.featureValue(for: projection)?.multiArrayValue else {
                    throw WorkerError.unexpectedModel
                }
                let body = try normalizedFrame(projectionArray)
                try writeAll(fd, lengthPrefix(body.count))
                try writeAll(fd, body)
            }
        }
    }

    static func main() async {
        do { try await run() }
        catch {
            // Keep model/tensor contents and any internal filesystem paths out of service logs.
            let summary = (error as? WorkerError).map { String(describing: $0) } ?? "model or tensor decoding failed"
            log("Smart native encoder stopped: \(summary)")
            Darwin.exit(1)
        }
    }
}
