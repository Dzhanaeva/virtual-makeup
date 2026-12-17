import CoreGraphics
import CoreVideo
import Foundation

@main
enum LipEdgeCheck {
    static func main() {
        var image: CVPixelBuffer?
        let status = CVPixelBufferCreate(nil, 120, 80, kCVPixelFormatType_32BGRA, nil, &image)
        guard status == kCVReturnSuccess, let image else { preconditionFailure("Missing BGRA buffer") }
        func paint(flat: Bool, isolated: Bool = false) {
            precondition(CVPixelBufferLockBaseAddress(image, []) == kCVReturnSuccess)
            defer { CVPixelBufferUnlockBaseAddress(image, []) }
            guard let base = CVPixelBufferGetBaseAddress(image) else { preconditionFailure() }
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            for y in 0..<80 {
                for x in 0..<120 {
                    let i = y * CVPixelBufferGetBytesPerRow(image) + x * 4
                    let lip = !flat && (!isolated || x == 60) &&
                        ((20..<34).contains(y) || (46..<60).contains(y))
                    bytes[i] = lip ? 72 : 145
                    bytes[i + 1] = lip ? 80 : 155
                    bytes[i + 2] = lip ? 165 : 200
                    bytes[i + 3] = 255
                }
            }
        }
        func ring(upper: CGFloat, lower: CGFloat) -> [CGPoint] {
            (0..<20).map { i in
                let x = CGFloat(20 + 8 * min(i, 20 - i))
                let y = i == 0 || i == 10 ? 40 : (i < 10 ? lower : upper)
                return CGPoint(x: x, y: y)
            }
        }
        let outer = ring(upper: 19, lower: 61)
        let inner = ring(upper: 33, lower: 47)
        func measure(_ transform: CGAffineTransform = .identity, opening: CGFloat = 0.1) -> [CGVector] {
            guard let result = LipEdgeRefinement.offsets(
                outer: outer.map { $0.applying(transform) },
                inner: inner.map { $0.applying(transform) }, opening: opening,
                imageToViewport: transform, buffer: image
            ) else { preconditionFailure("No result for a valid contour") }
            return result
        }
        paint(flat: true)
        precondition(measure().allSatisfy { $0 == .zero })
        paint(flat: false, isolated: true)
        precondition(measure().allSatisfy { $0 == .zero })
        paint(flat: false)
        let result = measure()
        precondition(result[5].dy < -0.3 && result[15].dy > 0.3)
        precondition(result[25].dy < -0.3 && result[35].dy > 0.3)
        precondition(result.allSatisfy { hypot($0.dx, $0.dy) <= 0.85 })
        precondition(measure(opening: 0).suffix(20).allSatisfy { $0 == .zero })
        let transform = CGAffineTransform(a: 0, b: -2, c: -2, d: 0, tx: 210, ty: 280)
        let mirrored = measure(transform)
        precondition(abs(mirrored[5].dx + result[5].dy * 2) < 1e-6)
        precondition(abs(mirrored[5].dy) < 1e-6)
        precondition(LipEdgeRefinement.offsets(
            outer: outer, inner: inner, opening: 0.1,
            imageToViewport: CGAffineTransform(scaleX: 0, y: 1), buffer: image) == nil)
        print("PASS: BGRA edge direction, bounds, flat and isolated signals, closed fold, mirror and rotation")
    }
}
