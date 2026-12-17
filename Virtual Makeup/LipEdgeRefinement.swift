import CoreGraphics
import CoreVideo
import Foundation

/// A short, source-frame search normal to each detected edge. The camera
/// supplies bounded corrections, never a new contour or a motion observation.
enum LipEdgeRefinement {
    static func offsets(outer: [CGPoint], inner: [CGPoint], opening: CGFloat,
                        imageToViewport: CGAffineTransform, buffer: CVPixelBuffer) -> [CGVector]? {
        guard outer.count == 20, inner.count == 20,
              LipCameraFrameMapping.isUsable(imageToViewport),
              CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA else { return nil }
        let inverse = imageToViewport.inverted()
        let points = (outer + inner).map { $0.applying(inverse) }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        guard points.allSatisfy({ $0.x >= 4 && $0.x < CGFloat(width) - 4 &&
                                  $0.y >= 4 && $0.y < CGFloat(height) - 4 }),
              hypot(points[10].x - points[0].x, points[10].y - points[0].y) >= 32,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let address = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let bytes = address.assumingMemoryBound(to: UInt8.self)

        func signal(_ index: Int) -> SIMD2<Float> {
            let b = Float(bytes[index])
            let g = Float(bytes[index + 1])
            let r = Float(bytes[index + 2])
            return SIMD2(0.299 * r + 0.587 * g + 0.114 * b, r - g)
        }

        func sample(_ p: CGPoint, _ normal: CGVector, _ distance: CGFloat) -> SIMD2<Float> {
            let x = p.x + normal.dx * distance - 0.5
            let y = p.y + normal.dy * distance - 0.5
            let index = Int(y) * stride + Int(x) * 4
            let fx = Float(x - floor(x))
            let fy = Float(y - floor(y))
            let top = signal(index) * (1 - fx) + signal(index + 4) * fx
            let bottom = signal(index + stride) * (1 - fx) + signal(index + stride + 4) * fx
            return top * (1 - fy) + bottom * fy
        }

        var offsets = [CGVector](repeating: .zero, count: points.count)
        for i in points.indices {
            let position = i % 20
            guard (2...8).contains(position) || (12...18).contains(position) else { continue }
            let point = points[i]
            let other = points[(i + 20) % 40]
            let thickness = hypot(point.x - other.x, point.y - other.y)
            guard thickness >= 3 else { continue }
            if i >= 20 {
                let opposite = points[40 - position]
                guard opening >= 0.035, hypot(point.x - opposite.x, point.y - opposite.y) >= 3 else {
                    continue
                }
            }
            let dx = points[i + 1].x - points[i - 1].x
            let dy = points[i + 1].y - points[i - 1].y
            let length = hypot(dx, dy)
            guard length > 1 else { continue }
            let normal = CGVector(dx: -dy / length, dy: dx / length)
            var weighted: CGFloat = 0
            var total: CGFloat = 0
            var strongest: CGFloat = 0
            var previous = sample(point, normal, -1.875)
            for step in -2...2 {
                let distance = CGFloat(step) * 0.75
                let next = sample(point, normal, distance + 0.375)
                let change = next - previous
                previous = next
                let score = CGFloat(abs(change.x) + 0.65 * abs(change.y))
                let weight = pow(min(max(score - 5, 0), 40), 2)
                weighted += distance * weight
                total += weight
                strongest = max(strongest, weight)
            }
            // Reject flat areas and diffuse or competing gradients.
            guard strongest >= 64, strongest >= total * 0.44 else { continue }
            let limit = min(0.85, thickness * 0.15)
            let shift = min(max(weighted / total * 0.65, -limit), limit)
            offsets[i] = CGVector(dx: normal.dx * shift, dy: normal.dy * shift)
        }

        var result = [CGVector](repeating: .zero, count: points.count)
        for i in 1..<(points.count - 1) {
            let delta = offsets[i]
            let supported = [offsets[i - 1], offsets[i + 1]].contains {
                delta.dx * $0.dx + delta.dy * $0.dy > 0.02
            }
            guard supported else { continue }
            result[i] = CGVector(
                dx: imageToViewport.a * delta.dx + imageToViewport.c * delta.dy,
                dy: imageToViewport.b * delta.dx + imageToViewport.d * delta.dy
            )
        }
        return result
    }
}
