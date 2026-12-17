import Foundation

// Shared by the CPU shimmer layer and the cached wax coverage mask.
enum LipTextureNoise {
    static func hash(x: UInt32, y: UInt32) -> UInt32 {
        var hash = (x &* 0x8da6b343) ^ (y &* 0xd8163841)
        hash ^= hash >> 16
        hash = hash &* 0x7feb352d
        hash ^= hash >> 15
        hash = hash &* 0x846ca68b
        return hash ^ (hash >> 16)
    }

    static func value(gridX: Float, gridY: Float) -> Float {
        let cellX = UInt32(floor(gridX))
        let cellY = UInt32(floor(gridY))
        let fractionX = gridX - floor(gridX)
        let fractionY = gridY - floor(gridY)
        let weightX = fractionX * fractionX * (3 - 2 * fractionX)
        let weightY = fractionY * fractionY * (3 - 2 * fractionY)
        let first = Float(hash(x: cellX, y: cellY) & 1023) / 1023
        let second = Float(hash(x: cellX + 1, y: cellY) & 1023) / 1023
        let third = Float(hash(x: cellX, y: cellY + 1) & 1023) / 1023
        let fourth = Float(hash(x: cellX + 1, y: cellY + 1) & 1023) / 1023
        let upper = first + (second - first) * weightX
        let lower = third + (fourth - third) * weightX
        return upper + (lower - upper) * weightY
    }
}

/// Distances are in texels at the reference texture height of 112.
struct LipLinerStroke {
    static let lowerReferenceOutset: CGFloat = 0.55
    private static let peakInset: CGFloat = 1.35
    private static let outerFeather: CGFloat = 3.35
    static let maximumOutwardEdge = outerFeather - peakInset

    private let pressure: CGFloat
    private let inwardFeather: CGFloat

    init(lower: Bool, arc: CGFloat, length: CGFloat) {
        let cornerDistance = min(arc, length - arc)
        let cornerFade = Self.smoothStep(cornerDistance / 14)
        let fromCenter = abs(2 * arc / length - 1)
        if lower {
            let side = Self.smoothStep(fromCenter / 0.65)
            pressure = (0.66 + 0.16 * side) * cornerFade
            inwardFeather = 12 - 2 * side
        } else {
            // Canonical landmarks 37 and 267 flank the dip of Cupid's bow.
            let bow = 1 - Self.smoothStep(abs(fromCenter - 0.20) / 0.26)
            pressure = (0.74 + 0.18 * bow) * cornerFade
            inwardFeather = 15 - 2 * bow
        }
    }

    /// The strongest deposit sits on the lip, even on the offset lower ring.
    func coverage(inwardDistance: CGFloat) -> CGFloat {
        let distance = inwardDistance - Self.peakInset
        let width = distance < 0 ? Self.outerFeather : inwardFeather
        return pressure * (1 - Self.smoothStep(abs(distance) / width))
    }

    func innerFade(distance: CGFloat) -> CGFloat {
        Self.smoothStep(distance / (inwardFeather * 0.25))
    }

    // Fixed UV frequencies keep the wax grain aligned across texture sizes.
    static func waxTransfer(u: Float, v: Float) -> CGFloat {
        let grain = LipTextureNoise.value(gridX: u * 168, gridY: v * 84)
        let variation = LipTextureNoise.value(gridX: u * 42, gridY: v * 21)
        return 1 + CGFloat((grain - 0.5) * 0.12 + (variation - 0.5) * 0.04)
    }

    private static func smoothStep(_ value: CGFloat) -> CGFloat {
        let t = min(max(value, 0), 1)
        return t * t * (3 - 2 * t)
    }
}
