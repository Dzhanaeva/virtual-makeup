import Foundation

enum LipInnerBoundaryLayout {
    // The visible lip stays painted through its inner edge. Recess shading
    // remains on the lip; an open mouth receives only subpixel antialiasing.
    static let referenceTextureHeight: CGFloat = 96
    static let mouthSolidPixels: CGFloat = 0.4
    static let mouthTransitionPixels: CGFloat = 0.75
    static let recessLipPixels: CGFloat = 1.40
    static let recessLipFraction: CGFloat = 0.28
    static let openRecessDarkening: CGFloat = 0.14
    static let closedRecessDarkening: CGFloat = 0.05

    /// Positive distance is inside the mouth; negative is on the lip surface.
    static func coverage(
        signedDistance: CGFloat,
        opening: CGFloat
    ) -> CGFloat {
        let distance = signedDistance * referenceTextureHeight
        let openCoverage = 1 - smoothStep(
            (distance - mouthSolidPixels) / mouthTransitionPixels
        )
        // A closed mouth has no transparent hole, regardless of how wide the
        // detector's inner polygon is. Its fold is represented by colour.
        let amount = min(max(opening, 0), 1)
        return 1 + (openCoverage - 1) * amount
    }

    static func recessShade(
        signedDistance: CGFloat,
        lipThickness: CGFloat,
        opening: CGFloat
    ) -> CGFloat {
        let distance = signedDistance * referenceTextureHeight
        let lipRamp = min(
            recessLipPixels,
            max(lipThickness * referenceTextureHeight * recessLipFraction, 0.001)
        )
        let depth = smoothStep((distance + lipRamp) / (lipRamp + mouthSolidPixels))
        let amount = min(max(opening, 0), 1)
        let darkening = closedRecessDarkening +
            (openRecessDarkening - closedRecessDarkening) * amount
        return 1 - darkening * depth
    }

    static func toothGuard(center: Float, support: Float, opening: Float) -> Float {
        center * Float(smoothStep(CGFloat((support - 0.65) / 1.60))) *
            Float(smoothStep(CGFloat((opening - 0.05) / 0.37)))
    }

    static func pigmentTransfer(grain: Float, relief: Float, matte: Bool) -> Float {
        let variation = (grain - 0.5) * 0.036 + min(max(relief, -0.5), 0.5) * 0.044
        return 0.989 + variation * (matte ? 1 : 0.55)
    }

    private static func smoothStep(_ value: CGFloat) -> CGFloat {
        let t = min(max(value, 0), 1)
        return t * t * (3 - 2 * t)
    }
}

enum LipMouthClosure {
    // The central five pairs span the same horizontal stations on opposite
    // arcs. A curved smile can have a large bounding box but almost no gap.
    static func pairedOpening(inner: [CGPoint], width: CGFloat, angle: CGFloat) -> CGFloat? {
        guard inner.count == 20, width.isFinite, width > 1, angle.isFinite else { return nil }
        let cosine = cos(angle)
        let sine = sin(angle)
        var gaps = [CGFloat]()
        for index in 3...7 {
            let lower = inner[index]
            let upper = inner[20 - index]
            let gap = abs((lower.y - upper.y) * cosine - (lower.x - upper.x) * sine)
            guard gap.isFinite else { return nil }
            gaps.append(gap / width)
        }
        gaps.sort()
        return (gaps[1] + gaps[2] + gaps[3]) / 3
    }

    static func filteredOpening(detected: CGFloat, arOpening: CGFloat, closed: Bool,
                                previous: CGFloat?, elapsed: TimeInterval) -> CGFloat {
        guard !closed else { return 0 }
        // AR evidence can advance the cutout, but cannot open it across a
        // visibly sealed fold. Release immediately on an unambiguous change.
        let target = max(detected, min(arOpening * 0.85, detected + 0.010))
        guard let previous, elapsed > 0, elapsed < 0.15,
              target < 0.055, abs(target - previous) < 0.035 else { return target }
        let response = 1 - exp(-elapsed / (target > previous ? 0.020 : 0.032))
        return previous + (target - previous) * CGFloat(response)
    }

    static func visibility(opening: CGFloat) -> CGFloat {
        let t = min(max((opening - 0.010) / 0.035, 0), 1)
        return t * t * (3 - 2 * t)
    }

    static func shouldHoldPair(mismatchSince: TimeInterval?, now: TimeInterval,
                               shapeTime: TimeInterval?, latestTime: TimeInterval?) -> Bool {
        guard let mismatchSince, let shapeTime, let latestTime else { return false }
        return (0...0.045).contains(now - mismatchSince) &&
            (0...0.100).contains(latestTime - shapeTime)
    }

    static func isClosed(arOpening: CGFloat, jawOpen: CGFloat, smile: CGFloat,
                         detectedOpening: CGFloat?, wasClosed: Bool?) -> Bool {
        guard arOpening.isFinite, jawOpen.isFinite, smile.isFinite,
              arOpening >= 0, jawOpen >= 0 else { return false }
        let smileAmount = min(max(smile, 0), 1)
        let closeOpening = 0.018 + smileAmount * 0.018
        let openOpening = 0.032 + smileAmount * 0.020
        let detectorSuggestsOpening = detectedOpening.map {
            $0.isFinite && $0 >= 0.055
        } ?? false
        let corroboratedOpening = detectorSuggestsOpening &&
            (arOpening >= 0.024 + smileAmount * 0.015 || jawOpen >= 0.09)

        if wasClosed == true {
            return arOpening < openOpening && jawOpen < 0.12 &&
                !corroboratedOpening
        }
        let initial = wasClosed == nil
        return arOpening < (initial ? closeOpening + 0.004 : closeOpening) &&
            jawOpen < (initial ? 0.085 : 0.075)
    }
}
