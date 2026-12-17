import ARKit
import SceneKit
import simd
import UIKit

/// A face-surface tint following the upper cheekbones toward the temples.
final class BlushRenderer {
    private static let textureSize = 256
    private static let shineTextureSize = 128
    private static let coverageSamples = makeCoverageSamples()

    private struct CoverageSample {
        let coverage: Double
    }

    private let node = SCNNode()
    private let shineNode = SCNNode()
    private let material = SCNMaterial()
    private let shineMaterial = SCNMaterial()
    private var style: BlushStyle?
    private var hasShineTexture = false
    private var triangleElement: SCNGeometryElement?
    private var triangleVertexCount = 0

    init() {
        node.name = "blush.cheekbones"
        node.renderingOrder = 80
        node.isHidden = true
        material.lightingModel = .constant
        // Multiply tints the camera image itself, retaining skin detail and light.
        material.blendMode = .multiply
        material.transparency = 1
        material.isDoubleSided = true
        material.readsFromDepthBuffer = true
        material.writesToDepthBuffer = false
        material.diffuse.magnificationFilter = .linear
        material.diffuse.minificationFilter = .linear
        material.diffuse.mipFilter = .linear

        shineNode.name = "blush.cameraShine"
        shineNode.renderingOrder = 81
        shineNode.isHidden = true
        shineMaterial.lightingModel = .constant
        shineMaterial.blendMode = .alpha
        shineMaterial.transparencyMode = .aOne
        shineMaterial.diffuse.contents = UIColor.white
        shineMaterial.transparent.textureComponents = .alpha
        shineMaterial.isDoubleSided = true
        shineMaterial.readsFromDepthBuffer = true
        shineMaterial.writesToDepthBuffer = false
        shineMaterial.transparent.magnificationFilter = .linear
        shineMaterial.transparent.minificationFilter = .linear
        shineMaterial.transparent.mipFilter = .linear
    }

    func attach(to faceNode: SCNNode) {
        if node.parent !== faceNode {
            node.removeFromParentNode()
            faceNode.addChildNode(node)
        }
        if shineNode.parent !== faceNode {
            shineNode.removeFromParentNode()
            faceNode.addChildNode(shineNode)
        }
    }

    func updateStyle(_ newStyle: BlushStyle) {
        guard newStyle != style else { return }
        guard newStyle.opacity > 0.001 else {
            style = newStyle
            node.isHidden = true
            shineNode.isHidden = true
            shineMaterial.transparent.contents = nil
            hasShineTexture = false
            return
        }
        guard let texture = Self.makeTexture(style: newStyle) else {
            clear()
            return
        }
        material.diffuse.contents = texture
        if newStyle.finish != .radiant || style?.finish != .radiant {
            shineMaterial.transparent.contents = nil
            hasShineTexture = false
        }
        shineMaterial.transparency = CGFloat(max(0, min(newStyle.opacity, 1)) * 0.15)
        style = newStyle
        node.isHidden = node.geometry == nil
        shineNode.isHidden = newStyle.finish != .radiant || !hasShineTexture || shineNode.geometry == nil
    }

    func render(faceAnchor: ARFaceAnchor) {
        guard let style, style.opacity > 0.001,
              let bounds = FaceBounds(vertices: faceAnchor.geometry.vertices),
              let element = element(for: faceAnchor.geometry) else {
            clear()
            return
        }

        let vertices = faceAnchor.geometry.vertices
        let positions = vertices.map { point in
            // The depth-only face mesh renders first. Lift the colour 1 mm to avoid z fighting.
            SCNVector3(point.x, point.y, point.z + 0.001)
        }
        let coordinates = vertices.map { point in
            let x = (point.x - bounds.centerX) / bounds.halfWidth
            let y = (point.y - bounds.minY) / bounds.height
            return CGPoint(x: CGFloat((x + 1) * 0.5), y: CGFloat(1 - y))
        }
        let sources = [
            SCNGeometrySource(vertices: positions),
            SCNGeometrySource(textureCoordinates: coordinates)
        ]
        let geometry = SCNGeometry(sources: sources, elements: [element])
        geometry.materials = [material]
        node.geometry = geometry
        node.isHidden = false
        if style.finish == .radiant, hasShineTexture {
            let shineGeometry = SCNGeometry(sources: sources, elements: [element])
            shineGeometry.materials = [shineMaterial]
            shineNode.geometry = shineGeometry
            shineNode.isHidden = false
        } else {
            shineNode.isHidden = true
        }
    }

    func clear() {
        node.isHidden = true
        shineNode.isHidden = true
    }

    func updateShineTexture(_ image: UIImage?) {
        shineMaterial.transparent.contents = image
        hasShineTexture = image != nil
        shineNode.isHidden = style?.finish != .radiant ||
            (style?.opacity ?? 0) <= 0.001 || !hasShineTexture || shineNode.geometry == nil
    }

    private func element(for geometry: ARFaceGeometry) -> SCNGeometryElement? {
        let count = geometry.vertices.count
        if count == triangleVertexCount, let triangleElement {
            return triangleElement
        }
        let indices = geometry.triangleIndices.map(Int32.init)
        guard count > 0, indices.count >= 3,
              indices.allSatisfy({ $0 >= 0 && Int($0) < count }) else {
            return nil
        }
        let data = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(
            data: data,
            primitiveType: .triangles,
            primitiveCount: indices.count / 3,
            bytesPerIndex: MemoryLayout<Int32>.size
        )
        triangleVertexCount = count
        triangleElement = element
        return element
    }

    private struct FaceBounds {
        let centerX: Float
        let halfWidth: Float
        let minY: Float
        let height: Float

        init?(vertices: [SIMD3<Float>]) {
            guard let first = vertices.first else { return nil }
            var minX = first.x
            var maxX = first.x
            var minY = first.y
            var maxY = first.y
            for point in vertices {
                guard point.x.isFinite, point.y.isFinite, point.z.isFinite else {
                    return nil
                }
                minX = min(minX, point.x)
                maxX = max(maxX, point.x)
                minY = min(minY, point.y)
                maxY = max(maxY, point.y)
            }
            guard maxX - minX > 0.02, maxY - minY > 0.02 else { return nil }
            centerX = (minX + maxX) * 0.5
            halfWidth = (maxX - minX) * 0.5
            self.minY = minY
            height = maxY - minY
        }
    }

    final class CameraShineSampler {
        private struct Candidate {
            let x: Double
            let y: Double
            let luminance: Double
            let coverage: Double
        }

        private struct Peak {
            var x: Double
            var y: Double
            var strength: Double
        }

        private var anchorIdentifier: UUID?
        private var previousTimestamp: TimeInterval?
        private var leftPeak = Peak(x: -0.72, y: 0.52, strength: 0)
        private var rightPeak = Peak(x: 0.72, y: 0.52, strength: 0)

        func makeTexture(frame: ARFrame,
                         faceAnchor: ARFaceAnchor,
                         orientation: UIInterfaceOrientation,
                         viewportSize: CGSize) -> UIImage? {
            guard viewportSize.width > 1, viewportSize.height > 1,
                  orientation != .unknown,
                  let bounds = FaceBounds(vertices: faceAnchor.geometry.vertices) else {
                return nil
            }
            let pixelBuffer = frame.capturedImage
            guard CVPixelBufferGetPlaneCount(pixelBuffer) > 0,
                  CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else {
                return nil
            }
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return nil }
            let imageWidth = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            let imageHeight = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
            let rowBytes = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            guard imageWidth > 1, imageHeight > 1, rowBytes >= imageWidth else { return nil }
            let lumaBytes = base.assumingMemoryBound(to: UInt8.self)
            let videoRange = CVPixelBufferGetPixelFormatType(pixelBuffer) ==
                kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            let imageToViewport = frame.displayTransform(
                for: orientation, viewportSize: viewportSize
            )
            let determinant = imageToViewport.a * imageToViewport.d -
                imageToViewport.b * imageToViewport.c
            guard determinant.isFinite, abs(determinant) > 0.000_001 else { return nil }
            let viewportToImage = imageToViewport.inverted()
            var leftCandidates: [Candidate] = []
            var rightCandidates: [Candidate] = []

            for vertex in faceAnchor.geometry.vertices {
                let x = Double((vertex.x - bounds.centerX) / bounds.halfWidth)
                let y = Double((vertex.y - bounds.minY) / bounds.height)
                guard x.isFinite, y.isFinite, abs(x) < 1, y > 0, y < 1 else { continue }
                let column = min(textureSize - 1, max(0, Int((x + 1) * 0.5 * Double(textureSize))))
                let row = min(textureSize - 1, max(0, Int((1 - y) * Double(textureSize))))
                let coverage = coverageSamples[row * textureSize + column].coverage
                guard coverage > 0.18 else { continue }

                let world = faceAnchor.transform * SIMD4<Float>(vertex.x, vertex.y, vertex.z, 1)
                guard world.x.isFinite, world.y.isFinite, world.z.isFinite,
                      world.w.isFinite, abs(world.w) > 0.000_001 else { continue }
                let screen = frame.camera.projectPoint(
                    SIMD3<Float>(world.x, world.y, world.z) / world.w,
                    orientation: orientation,
                    viewportSize: viewportSize
                )
                guard screen.x.isFinite, screen.y.isFinite else { continue }
                let viewportPoint = CGPoint(
                    x: screen.x / viewportSize.width,
                    y: screen.y / viewportSize.height
                )
                let imagePoint = viewportPoint.applying(viewportToImage)
                guard imagePoint.x >= 0, imagePoint.x < 1,
                      imagePoint.y >= 0, imagePoint.y < 1 else { continue }
                let pixelX = min(imageWidth - 1, Int(imagePoint.x * CGFloat(imageWidth)))
                let pixelY = min(imageHeight - 1, Int(imagePoint.y * CGFloat(imageHeight)))
                let rawLuma = Double(lumaBytes[pixelY * rowBytes + pixelX])
                let luminance = videoRange ?
                    max(0, min((rawLuma - 16) / 219, 1)) : rawLuma / 255
                let candidate = Candidate(x: x, y: y, luminance: luminance, coverage: coverage)
                if x < 0 {
                    leftCandidates.append(candidate)
                } else {
                    rightCandidates.append(candidate)
                }
            }

            if anchorIdentifier != faceAnchor.identifier ||
                previousTimestamp.map({ frame.timestamp - $0 > 0.4 || frame.timestamp <= $0 }) == true {
                anchorIdentifier = faceAnchor.identifier
                leftPeak = Peak(x: -0.72, y: 0.52, strength: 0)
                rightPeak = Peak(x: 0.72, y: 0.52, strength: 0)
                previousTimestamp = nil
            }
            let elapsed = previousTimestamp.map { min(max(frame.timestamp - $0, 0), 0.3) } ?? 0.1
            previousTimestamp = frame.timestamp
            let response = 1 - exp(-elapsed / 0.16)
            Self.update(&leftPeak, toward: Self.peak(in: leftCandidates), response: response)
            Self.update(&rightPeak, toward: Self.peak(in: rightCandidates), response: response)
            let faceInCamera = simd_inverse(frame.camera.transform) * faceAnchor.transform
            let faceForward = faceInCamera.columns.2
            let yawDegrees = Double(atan2(abs(faceForward.x), abs(faceForward.z)) * 180 / .pi)
            let yawProgress = max(0, min((yawDegrees - 4) / 19, 1))
            let easedYaw = yawProgress * yawProgress * (3 - 2 * yawProgress)
            let viewStrength = 0.08 + 0.92 * easedYaw
#if DEBUG
            LipDebugLog.throttled(
                "blush_shine_samples", interval: 1,
                "blush_shine samples=\(leftCandidates.count)/\(rightCandidates.count) " +
                    "strength=\(String(format: "%.2f", leftPeak.strength))/" +
                    "\(String(format: "%.2f", rightPeak.strength)) " +
                    "view=\(String(format: "%.2f", viewStrength))"
            )
#endif
            return makeShineTexture(viewStrength: viewStrength)
        }

        private static func peak(in candidates: [Candidate]) -> Peak? {
            guard candidates.count >= 6 else { return nil }
            let luminances = candidates.map(\.luminance).sorted()
            let threshold = max(0.42, luminances[luminances.count / 2] + 0.04)
            var weightedCandidates: [(candidate: Candidate, weight: Double)] = []
            for candidate in candidates {
                let progress = max(0, min((candidate.luminance - threshold) / 0.14, 1))
                let weight = progress * progress * (3 - 2 * progress) * candidate.coverage
                guard weight > 0.06 else { continue }
                weightedCandidates.append((candidate, weight))
            }
            guard weightedCandidates.count >= 2 else { return nil }
            var strongestCluster: (x: Double, y: Double, weight: Double)?
            for seed in weightedCandidates {
                var weightedX = 0.0
                var weightedY = 0.0
                var totalWeight = 0.0
                var support = 0
                for sample in weightedCandidates {
                    let dx = (sample.candidate.x - seed.candidate.x) / 0.16
                    let dy = (sample.candidate.y - seed.candidate.y) / 0.07
                    guard dx * dx + dy * dy < 1 else { continue }
                    weightedX += sample.candidate.x * sample.weight
                    weightedY += sample.candidate.y * sample.weight
                    totalWeight += sample.weight
                    support += 1
                }
                guard support >= 2, totalWeight > 0.35,
                      totalWeight > (strongestCluster?.weight ?? 0) else { continue }
                strongestCluster = (
                    x: weightedX / totalWeight,
                    y: weightedY / totalWeight,
                    weight: totalWeight
                )
            }
            guard let strongestCluster else { return nil }
            return Peak(
                x: strongestCluster.x,
                y: strongestCluster.y,
                strength: min(1, strongestCluster.weight / 2.5)
            )
        }

        private static func update(_ peak: inout Peak, toward target: Peak?, response: Double) {
            guard let target else {
                peak.strength *= 1 - response
                return
            }
            if peak.strength < 0.02 {
                peak.x = target.x
                peak.y = target.y
            } else {
                peak.x += (target.x - peak.x) * response
                peak.y += (target.y - peak.y) * response
            }
            peak.strength += (target.strength - peak.strength) * response
        }

        private func makeShineTexture(viewStrength: Double) -> UIImage? {
            guard max(leftPeak.strength, rightPeak.strength) > 0.01 else { return nil }
            var pixels = [UInt8](repeating: 0, count: shineTextureSize * shineTextureSize * 4)
            for row in 0..<shineTextureSize {
                let y = 1 - (Double(row) + 0.5) / Double(shineTextureSize)
                for column in 0..<shineTextureSize {
                    let x = ((Double(column) + 0.5) / Double(shineTextureSize) - 0.5) * 2
                    let coverage = coverageSamples[
                        min(textureSize - 1, row * textureSize / shineTextureSize) * textureSize +
                        min(textureSize - 1, column * textureSize / shineTextureSize)
                    ].coverage
                    guard coverage > 0 else { continue }
                    let peak = x < 0 ? leftPeak : rightPeak
                    let coreX = (x - peak.x) / 0.075
                    let coreY = (y - peak.y) / 0.028
                    let haloX = (x - peak.x) / 0.19
                    let haloY = (y - peak.y) / 0.08
                    let core = exp(-0.5 * (coreX * coreX + coreY * coreY))
                    let halo = exp(-0.5 * (haloX * haloX + haloY * haloY))
                    let alpha = min(1, pow(coverage, 0.7) * peak.strength * viewStrength *
                        (0.72 * core + 0.10 * halo))
                    pixels[(row * shineTextureSize + column) * 4 + 3] =
                        UInt8((alpha * 255).rounded())
                }
            }
            let data = Data(pixels)
            guard let provider = CGDataProvider(data: data as CFData),
                  let image = CGImage(
                    width: shineTextureSize,
                    height: shineTextureSize,
                    bitsPerComponent: 8,
                    bitsPerPixel: 32,
                    bytesPerRow: shineTextureSize * 4,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                    provider: provider,
                    decode: nil,
                    shouldInterpolate: true,
                    intent: .defaultIntent
                  ) else { return nil }
            return UIImage(cgImage: image)
        }
    }

    private static func makeCoverageSamples() -> [CoverageSample] {
        var samples = [CoverageSample](
            repeating: CoverageSample(coverage: 0),
            count: textureSize * textureSize
        )
        for row in 0..<textureSize {
            let y = 1 - (Double(row) + 0.5) / Double(textureSize)
            for column in 0..<textureSize {
                let x = ((Double(column) + 0.5) / Double(textureSize) - 0.5) * 2
                let cheekX = abs(x)
                // Keep the inner cheek below the temple-side rise and above the cheek apple.
                let arcX = cheekX - 0.55
                let curvature = arcX < 0 ? -0.22 : 0.42
                let ridgeY = 0.49 + curvature * arcX * arcX
                let horizontalCenter = 0.72
                let horizontalRadius = cheekX < horizontalCenter ? 0.47 : 0.5
                let horizontalProgress = abs(cheekX - horizontalCenter) / horizontalRadius
                let verticalProgress = abs(y - ridgeY) / 0.19
                guard horizontalProgress < 1, verticalProgress < 1 else { continue }

                let horizontalCoverage = 1 - horizontalProgress * horizontalProgress * (3 - 2 * horizontalProgress)
                let verticalCoverage = 1 - verticalProgress * verticalProgress * (3 - 2 * verticalProgress)
                samples[row * textureSize + column] = CoverageSample(
                    coverage: horizontalCoverage * verticalCoverage
                )
            }
        }
        return samples
    }

    private static func makeTexture(style: BlushStyle) -> UIImage? {
        let red = Double((style.color.sourceSRGBHex >> 16) & 0xFF) / 255
        let green = Double((style.color.sourceSRGBHex >> 8) & 0xFF) / 255
        let blue = Double(style.color.sourceSRGBHex & 0xFF) / 255
        let brightest = max(red, max(green, blue))
        guard brightest > 0 else { return nil }
        let shadeDepth = 1 - 0.22 * (1 - brightest)
        let tintRed = shadeDepth * red / brightest
        let tintGreen = shadeDepth * green / brightest
        let tintBlue = shadeDepth * blue / brightest
        let strength = style.density.coverage * max(0, min(style.opacity, 1)) * 0.72
        var pixels = [UInt8](repeating: 255, count: textureSize * textureSize * 4)

        for (index, sample) in coverageSamples.enumerated() where sample.coverage > 0 {
            let tintAmount = strength * sample.coverage
            let offset = index * 4
            pixels[offset] = UInt8(((1 - tintAmount * (1 - tintRed)) * 255).rounded())
            pixels[offset + 1] = UInt8(((1 - tintAmount * (1 - tintGreen)) * 255).rounded())
            pixels[offset + 2] = UInt8(((1 - tintAmount * (1 - tintBlue)) * 255).rounded())
        }

        let data = Data(pixels)
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(
                width: textureSize,
                height: textureSize,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: textureSize * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else { return nil }
        return UIImage(cgImage: image)
    }
}
