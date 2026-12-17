import CoreGraphics
import Foundation
import Metal

@main
enum LipInnerBoundaryCheck {
    static func main() throws {
        func require(_ value: Bool, _ message: String) {
            precondition(value, message)
        }
        func coverage(_ distance: CGFloat, opening: CGFloat) -> CGFloat {
            LipInnerBoundaryLayout.coverage(
                signedDistance: distance /
                    LipInnerBoundaryLayout.referenceTextureHeight,
                opening: opening
            )
        }
        func shade(_ distance: CGFloat, opening: CGFloat, thickness: CGFloat) -> CGFloat {
            LipInnerBoundaryLayout.recessShade(
                signedDistance: distance /
                    LipInnerBoundaryLayout.referenceTextureHeight,
                lipThickness: thickness /
                    LipInnerBoundaryLayout.referenceTextureHeight,
                opening: opening
            )
        }

        require(coverage(-10, opening: 1) == 1, "Lip body must keep full coverage")
        require(coverage(-0.01, opening: 1) == 1, "Visible inner lip must remain painted")
        require(coverage(0, opening: 1) == 1, "Wet line must not be underpainted")
        let openSolid = LipInnerBoundaryLayout.mouthSolidPixels
        let openEnd = openSolid + LipInnerBoundaryLayout.mouthTransitionPixels
        require(coverage(openSolid * 0.5, opening: 1) == 1,
                "Visible wet line must stay painted")
        require(coverage(openSolid + 0.1, opening: 1) < 1,
                "Coverage must fade after the wet line")
        require(coverage((openSolid + openEnd) * 0.5, opening: 1) > 0,
                "Open mouth transition must be gradual")
        require(coverage(openEnd + 0.05, opening: 1) == 0,
                "Open mouth must remain clear")
        require(coverage(openEnd + 0.05, opening: 0.25) == 0.75,
                "A partial opening must use the visibility curve only once")
        var smile = [CGPoint](repeating: .zero, count: 20)
        for i in 1...9 {
            let p = CGPoint(x: CGFloat(i * 10), y: CGFloat((i - 5) * (i - 5)))
            smile[i] = p
            smile[20 - i] = p
        }
        smile[5].y += 6
        require(LipMouthClosure.pairedOpening(inner: smile, width: 100, angle: 0) == 0,
                "A smile and one noisy point must not open the mask")
        let rotation = CGAffineTransform(rotationAngle: 0.42)
        for i in 1...9 { smile[i].y += 4 }
        let gap = LipMouthClosure.pairedOpening(
            inner: smile.map { $0.applying(rotation) }, width: 100, angle: 0.42)
        require(abs((gap ?? 0) - 0.04) < 1e-6, "Paired opening must follow head roll")
        let partial = LipMouthClosure.filteredOpening(
            detected: 0.025, arOpening: 0.02, closed: false, previous: 0.020, elapsed: 1.0 / 30)
        require(partial > 0.020 && partial < 0.025, "Small changes must be filtered")
        require(LipMouthClosure.filteredOpening(
            detected: 0.06, arOpening: 0.07, closed: true, previous: 0.06, elapsed: 1.0 / 60) == 0,
            "Confident closure must fill the fold immediately")
        require(LipMouthClosure.visibility(opening: 0.05) == 1, "An open mouth must clear")
        require(LipMouthClosure.visibility(opening: 0.030) -
                LipMouthClosure.visibility(opening: 0.023) < 0.31, "Aperture transition too abrupt")
        require(LipMouthClosure.shouldHoldPair(mismatchSince: 1, now: 1.02, shapeTime: 0.93, latestTime: 0.97),
                "A short mismatch should keep a matched pair")
        require(!LipMouthClosure.shouldHoldPair(mismatchSince: 1, now: 1.06, shapeTime: 0.93, latestTime: 0.97),
                "A delayed completion must not freeze the pose")
        require(!LipMouthClosure.shouldHoldPair(mismatchSince: 1, now: 1.02, shapeTime: 0.7, latestTime: 0.97),
                "Never revive a stale contour")
        require(LipInnerBoundaryLayout.toothGuard(center: 1, support: 0, opening: 1) == 0,
                "A single highlight cannot remove pigment")
        require(LipInnerBoundaryLayout.toothGuard(center: 1, support: 3, opening: 1) == 1,
                "Protect a bright connected tooth region")
        require(LipInnerBoundaryLayout.toothGuard(center: 1, support: 4, opening: 0) == 0,
                "Do not remove pigment on a closed mouth")
        for distance in [CGFloat(1.5), 4, 12, 20] {
            require(coverage(distance, opening: 0) == 1,
                    "Closed inner polygon must remain filled")
        }
        require(LipMouthClosure.isClosed(
            arOpening: 0.012, jawOpen: 0.03, smile: 0,
            detectedOpening: 0.08, wasClosed: nil
        ), "A detector gap must not open a relaxed mouth")
        require(LipMouthClosure.isClosed(
            arOpening: 0.022, jawOpen: 0.06, smile: 0,
            detectedOpening: 0.08, wasClosed: true
        ), "Closed state must survive small ARKit movement")
        require(!LipMouthClosure.isClosed(
            arOpening: 0.025, jawOpen: 0.10, smile: 0,
            detectedOpening: 0.07, wasClosed: true
        ), "Corroborated opening must reveal the mouth immediately")
        require(!LipMouthClosure.isClosed(
            arOpening: 0.024, jawOpen: 0.06, smile: 0,
            detectedOpening: 0.04, wasClosed: false
        ), "Open state must survive small ARKit movement")
        require(LipMouthClosure.isClosed(
            arOpening: 0.012, jawOpen: 0.03, smile: 0,
            detectedOpening: 0.08, wasClosed: false
        ), "A relaxed mouth must close again")
        require(shade(-3, opening: 1, thickness: 24) == 1,
                "Recess shade must not darken the lip body")
        require(shade(-0.2, opening: 1, thickness: 24) < shade(-1, opening: 1, thickness: 24),
                "Recess shading must stay on the visible lip")
        require(shade(0, opening: 0, thickness: 24) > shade(0, opening: 1, thickness: 24),
                "Closed mouth must not gain a dark stripe")

        var cases: [SIMD4<Float>] = []
        var expected: [SIMD4<Float>] = []
        for opening in [CGFloat(0), 0.10, 0.25, 0.5, 0.75, 1] {
            for thickness in [CGFloat(2), 5, 8, 24] {
                var previous: CGFloat = 1
                for step in -80...160 {
                    let distance = CGFloat(step) / 8
                    let alpha = coverage(distance, opening: opening)
                    require(alpha.isFinite && (0...1).contains(alpha), "Invalid coverage")
                    require(alpha <= previous + 0.000001, "Coverage reverses toward the mouth")
                    previous = alpha
                    for scale: Float in [0.75, 1, 2] {
                        cases.append(SIMD4(Float(distance), Float(thickness), Float(opening), scale))
                        expected.append(SIMD4(
                            Float(alpha),
                            Float(shade(distance, opening: opening, thickness: thickness)),
                            LipInnerBoundaryLayout.toothGuard(
                                center: 0.9, support: Float(thickness) / 4, opening: Float(opening)),
                            LipInnerBoundaryLayout.pigmentTransfer(
                                grain: Float(opening), relief: Float(distance), matte: scale > 1)
                        ))
                    }
                }
            }
        }

        let source = try String(contentsOfFile: "Virtual Makeup/MetalLipColorCompositor.swift", encoding: .utf8)
        guard let start = source.range(of: "private static let shaderSource = #\"\"\""),
              let end = source.range(of: "\"\"\"#", range: start.upperBound..<source.endIndex) else {
            throw NSError(domain: "LipInnerBoundaryCheck", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Production shader source unavailable"])
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            print("PASS: paired opening, synchronized cutout, tooth protection and pigment transfer; Metal GPU unavailable on this host")
            return
        }
        let shader = String(source[start.upperBound..<end.lowerBound]) + """

        kernel void lip_profile_check(
            const device float4 *cases [[buffer(0)]],
            device float4 *results [[buffer(1)]],
            uint index [[thread_position_in_grid]]) {
            float4 item = cases[index];
            LipFeatherUniforms profile = {};
            profile.innerMouthSolidPixels = \(LipInnerBoundaryLayout.mouthSolidPixels) * item.w;
            profile.innerMouthTransitionPixels = \(LipInnerBoundaryLayout.mouthTransitionPixels) * item.w;
            profile.recessLipPixels = \(LipInnerBoundaryLayout.recessLipPixels) * item.w;
            profile.recessLipFraction = \(LipInnerBoundaryLayout.recessLipFraction);
            profile.openRecessDarkening = \(LipInnerBoundaryLayout.openRecessDarkening);
            profile.closedRecessDarkening = \(LipInnerBoundaryLayout.closedRecessDarkening);
            profile.apertureClosure = 1.0 - item.z;
            results[index] = float4(
                lip_inner_coverage(item.x * item.w, profile),
                lip_inner_recess_shade(item.x * item.w, item.y * item.w, profile),
                lip_tooth_guard(0.9, item.y / 4.0, item.z),
                lip_pigment_transfer(item.z, item.x, item.w > 1.0)
            );
        }
        """
        let library = try device.makeLibrary(source: shader, options: nil)
        guard let function = library.makeFunction(name: "lip_profile_check"),
              let compositor = library.makeFunction(name: "lip_composite"),
              let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder(),
              let inputs = cases.withUnsafeBytes({ bytes in
                  bytes.baseAddress.flatMap {
                      device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
                  }
              }),
              let outputs = device.makeBuffer(length: expected.count * MemoryLayout<SIMD4<Float>>.stride,
                                              options: .storageModeShared) else {
            throw NSError(domain: "LipInnerBoundaryCheck", code: 2)
        }
        for name in ["lip_fragment", "liner_fragment"] {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = library.makeFunction(name: "lip_vertex")
            descriptor.fragmentFunction = library.makeFunction(name: name)
            descriptor.colorAttachments[0].pixelFormat = name == "lip_fragment" ? .rgba16Float : .rgba8Unorm
            if name == "lip_fragment" { descriptor.colorAttachments[1].pixelFormat = .rg16Float }
            _ = try device.makeRenderPipelineState(descriptor: descriptor)
        }
        _ = try device.makeComputePipelineState(function: compositor)
        let pipeline = try device.makeComputePipelineState(function: function)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(inputs, offset: 0, index: 0)
        encoder.setBuffer(outputs, offset: 0, index: 1)
        encoder.dispatchThreads(MTLSize(width: expected.count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth,
                                                               height: 1, depth: 1))
        encoder.endEncoding()
        commandBuffer.commit()
        // Blocking is confined to this offline check, never the app compositor.
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
        require(commandBuffer.status == .completed, "GPU check did not complete")
        let actual = outputs.contents().bindMemory(to: SIMD4<Float>.self, capacity: expected.count)
        var maximumError: Float = 0
        for index in expected.indices {
            for channel in 0..<4 {
                require(actual[index][channel].isFinite, "Metal produced non-finite output")
                maximumError = max(maximumError, abs(actual[index][channel] - expected[index][channel]))
            }
        }
        require(maximumError < 0.00002, "CPU/Metal inner profile mismatch: \(maximumError)")
        print("PASS: paired opening, synchronized cutout, tooth protection and pigment transfer; \(expected.count) CPU/Metal comparisons, max error \(maximumError)")
    }
}
