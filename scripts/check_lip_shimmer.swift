import Foundation
import Metal
import simd

@main
enum LipShimmerCheck {
    static func main() throws {
        func sample(_ seconds: Double, _ yaw: Float = 0) -> LipShimmer {
            LipShimmer(cameraAxis: SIMD3(sin(yaw), 0, cos(yaw)), captureTime: seconds)
        }
        let front = sample(0)
        let next = sample(1.7)
        let beforeWrap = sample(119.9999)
        let left = sample(0, -0.36)
        let right = sample(0, 0.36)
        precondition(left.angles.x < 0 && right.angles.x > 0)
        precondition(sample(120).phase == front.phase)
        precondition(LipShimmer.illumination(center: 0, surround: 0) == 0)
        precondition(LipShimmer.illumination(center: 0.02, surround: 0.10) <
                     LipShimmer.illumination(center: 0.10, surround: 0.10))

        var inputs = [SIMD4<Float>]()
        var expected = [SIMD4<Float>]()
        for width in [128, 160, 224, 256] {
            var bright = 0, changing = 0, directional = 0
            var total: Float = 0
            var count = 0
            for y in (width / 8)..<(3 * width / 8) {
                for x in (width / 8)..<(7 * width / 8) {
                    let uv = (SIMD2(Float(x), Float(y)) + 0.5) / SIMD2(Float(width), Float(width / 2))
                    func coat(_ frame: LipShimmer, _ gate: Float = 1) -> SIMD4<Float> {
                        frame.coat(uv: uv, width: Float(width), light: 1, shine: 0,
                                   intensity: 3, innerGate: { gate })
                    }
                    let value = coat(front)
                    precondition(value.min() >= 0 && value.max() <= value.w && value.w <= 1)
                    precondition(abs(coat(beforeWrap).w - value.w) < 0.001)
                    precondition(coat(front, 0).w <= 0.01201)
                    precondition(front.coat(uv: uv, width: Float(width), light: 1, shine: 1,
                                             intensity: 0, innerGate: { 1 }) == .zero)
                    if value.w > 0.08 { bright += 1 }
                    if abs(coat(next).w - value.w) > 0.04 { changing += 1 }
                    if abs(coat(left).w - coat(right).w) > 0.025 { directional += 1 }
                    total += value.w
                    count += 1
                    let frame = [front, right, next, left][(x + y) % 4]
                    inputs.append(SIMD4(uv.x, uv.y, Float(width), frame.phase))
                    inputs.append(SIMD4(frame.angles.x, frame.angles.y, 0, 0))
                    expected.append(coat(frame))
                }
            }
            print("width=\(width) samples=\(count) bright=\(bright) changing=\(changing) directional=\(directional) mean=\(total / Float(count))")
            precondition(bright > 0 && bright < count / 10)
            precondition(changing > count / 100 && directional > count / 500)
        }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            print("PASS: CPU shimmer, Metal unavailable")
            return
        }
        let source = try String(contentsOfFile: "Virtual Makeup/MetalLipColorCompositor.swift", encoding: .utf8)
        guard let start = source.range(of: "private static let shaderSource = #\"\"\""),
              let end = source.range(of: "\"\"\"#", range: start.upperBound..<source.endIndex) else {
            throw NSError(domain: "LipShimmerCheck", code: 1)
        }
        let shader = String(source[start.upperBound..<end.lowerBound]) + """

        kernel void check_shimmer(const device float4 *input [[buffer(0)]],
                                  device float4 *output [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
            float4 sample = input[2 * i];
            float2 angles = input[2 * i + 1].xy;
            float2 fine = lip_shimmer_facet(sample.xy, sample.z, angles, sample.w, false);
            float2 accent = lip_shimmer_facet(sample.xy, sample.z, angles, sample.w, true);
            output[i] = lip_shimmer_coat(sample.xy, angles, 1.0, 0.0, fine, accent, 1.0);
        }
        """
        let library = try device.makeLibrary(source: shader, options: nil)
        guard let function = library.makeFunction(name: "check_shimmer"),
              let apply = library.makeFunction(name: "lip_apply_shine"),
              let buffer = queue.makeCommandBuffer(),
              let encoder = buffer.makeComputeCommandEncoder(),
              let data = inputs.withUnsafeBytes({ bytes in
                  bytes.baseAddress.flatMap {
                      device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
                  }
              }),
              let results = device.makeBuffer(length: expected.count * MemoryLayout<SIMD4<Float>>.stride,
                                              options: .storageModeShared) else {
            throw NSError(domain: "LipShimmerCheck", code: 2)
        }
        _ = try device.makeComputePipelineState(function: apply)
        let pipeline = try device.makeComputePipelineState(function: function)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(data, offset: 0, index: 0)
        encoder.setBuffer(results, offset: 0, index: 1)
        encoder.dispatchThreads(MTLSize(width: expected.count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth,
                                                               height: 1, depth: 1))
        encoder.endEncoding()
        buffer.commit()
        buffer.waitUntilCompleted()
        if let error = buffer.error { throw error }
        precondition(buffer.status == .completed)
        let actual = results.contents().bindMemory(to: SIMD4<Float>.self, capacity: expected.count)
        var maximumError: Float = 0
        for index in expected.indices {
            let error = simd_abs(actual[index] - expected[index]).max()
            precondition(error.isFinite)
            maximumError = max(maximumError, error)
        }
        print("CPU/Metal shimmer: \(expected.count) comparisons, maximum error \(maximumError)")
        precondition(maximumError < 0.0005)
    }
}
