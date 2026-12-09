import CoreML
import Foundation

@main enum Plan {
    static func run(_ url: URL) async throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
        guard case let .program(program) = plan.modelStructure else { throw Failure.noPlan }
        var gpu = 0, cpu = 0, unknown = 0, heavy = [String: Int]()
        func walk(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                if let usage = plan.deviceUsage(for: op) {
                    switch usage.preferred {
                    case let .gpu(device):
                        gpu += 1
                        let opType = String(op.operatorName.split(separator: ".").last ?? "")
                        if ["conv", "linear", "matmul"].contains(opType) {
                            heavy[opType, default: 0] += 1
                        }
                        if gpu == 1 { print(url.lastPathComponent, "GPU device", device.metalDevice.name) }
                    case .cpu: cpu += 1
                    default: unknown += 1
                    }
                }
                for nested in op.blocks { walk(nested) }
            }
        }
        for fn in program.functions.values { walk(fn.block) }
        print(url.lastPathComponent, "preferred GPU", gpu, "CPU", cpu, "other", unknown, "heavy", heavy)
        guard !heavy.isEmpty else { throw Failure.noPlan }
    }
    enum Failure: Error { case noPlan }
    static func main() async throws {
        for url in CommandLine.arguments.dropFirst() {
            try await run(URL(fileURLWithPath: url, isDirectory: true))
        }
    }
}
