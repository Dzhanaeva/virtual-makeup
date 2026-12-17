import Foundation
import simd

/// One source-frame sample, shared by the GPU and fallback compositor.
struct LipShimmer {
    let angles: SIMD2<Float>
    let phase: Float

    init(cameraAxis: SIMD3<Float>, captureTime: TimeInterval) {
        let limit: Float = 65 * .pi / 180
        func bounded(_ value: Float) -> Float {
            value.isFinite ? min(max(value, -limit), limit) : 0
        }
        angles = SIMD2(bounded(atan2(cameraAxis.x, abs(cameraAxis.z))),
                       bounded(atan2(cameraAxis.y, hypot(cameraAxis.x, cameraAxis.z))))
        // Whole cycles per two minutes keep the clock continuous at the wrap.
        phase = captureTime.isFinite ?
            Float(captureTime.truncatingRemainder(dividingBy: 120) / 120) : 0
    }

    static func illumination(center: Float, surround: Float) -> Float {
        let exposure = smooth((max(center, surround * 0.65) - 0.004) / 0.096)
        return exposure * min(max(center / max(surround, 0.008), 0.5), 1.15)
    }

    private static func smooth(_ value: Float) -> Float {
        let x = min(max(value, 0), 1)
        return x * x * (3 - 2 * x)
    }

    private static func ease(_ value: Float) -> Float {
        let x = min(max(value, 0), 1)
        return x * x * x * (10 + x * (6 * x - 15))
    }

    private func tint(_ uv: SIMD2<Float>) -> SIMD3<Float> {
        let offset = simd_dot(uv - 0.5, SIMD2(3.8, 1.2)) + simd_dot(angles, SIMD2(4.2, 3))
        let band = 1.5 + 1.5 * sin(offset)
        let rose = mix(SIMD3<Float>(1, 0.72, 0.40), SIMD3(1, 0.54, 0.72), t: Self.smooth(band))
        let lilac = mix(rose, SIMD3(0.68, 0.60, 1), t: Self.smooth(band - 1))
        return mix(lilac, SIMD3(0.52, 0.83, 1), t: Self.smooth(band - 2))
    }

    /// The four closest cell centres cover every fine flake within the
    /// filtered footprint. Jitter is fixed in UV space, including across seams.
    private func facet(uv: SIMD2<Float>, width: Float, coarse: Bool) -> SIMD2<Float> {
        let columns: Float = coarse ? 48 : 192
        let grid = uv * SIMD2(columns, columns * 0.5)
        let origin = grid - (coarse ? 0 : 0.5)
        let column = Int(floor(origin.x))
        let row = Int(floor(origin.y))
        var nearest: Float = .infinity
        var offset = SIMD2<Float>.zero
        var seed: UInt32 = 0
        for y in row...(row + (coarse ? 0 : 1)) {
            for x in column...(column + (coarse ? 0 : 1)) {
                let hash = LipTextureNoise.hash(x: UInt32(truncatingIfNeeded: x),
                                                y: UInt32(truncatingIfNeeded: y))
                if coarse && (hash & 255) % 13 != 0 { return .zero }
                let jitter = SIMD2(Float(hash & 255), Float(hash >> 24)) / 255 - 0.5
                let center = SIMD2(Float(x), Float(y)) + 0.5 + jitter * (coarse ? 0.38 : 0.68)
                let delta = grid - center
                let d2 = simd_length_squared(delta)
                if d2 < nearest {
                    nearest = d2
                    offset = delta
                    seed = hash
                }
            }
        }
        let a = Float(seed & 255) / 255
        let b = Float((seed >> 8) & 255) / 255
        let c = Float((seed >> 16) & 255) / 255
        let d = Float(seed >> 24) / 255
        // Decouple timing from the jittered position and facet orientation.
        let start = Float((seed &* 0x9e3779b9) >> 16) / 65536
        let cycle = phase * (12 + Float((seed >> 13) & 7)) + start
        let progress = (cycle - floor(cycle)) / (0.28 + 0.18 * c)
        guard progress < 1 else { return .zero }
        let crest = 0.40 + 0.10 * a
        let pulse = Self.ease(min(progress / crest, (1 - progress) / (1 - crest)))
        let peak = Self.smooth((pulse - 0.65) / 0.35)

        // Approximate a pixel footprint on the small colour target. Broaden
        // subpixel facets while reducing their peak to preserve reflected energy.
        let rotation = d * (2 * Float.pi)
        let axis = SIMD2(cos(rotation), sin(rotation))
        let local = SIMD2(simd_dot(offset, axis), simd_dot(offset, SIMD2(-axis.y, axis.x)))
        let radii = (coarse ? SIMD2<Float>(0.10, 0.08) : SIMD2(0.14, 0.11)) + SIMD2(b, c) * 0.08
        let blur = min(0.46, 0.44 * columns / width)
        let footprint = (radii * radii + blur * blur).squareRoot()
        let p = local / footprint
        let edge = max(abs(p.x), abs(p.y), (abs(p.x) + abs(p.y)) * 0.68)
        let shape = 1 - Self.smooth((edge - 0.32) / 0.88)
        guard shape > 0 else { return .zero }
        let area = radii.x * radii.y / (footprint.x * footprint.y)
        let relief = 0.70 + 0.30 * Self.smooth(0.5 + p.x * 0.4 + p.y * 0.2)

        let slope = (uv - 0.5) * SIMD2<Float>(0.45, 0.32) + SIMD2(0, 0.12)
        let error = (SIMD2(b, c) - 0.5) * 0.95 - slope + angles * 0.70
        let distance = simd_length_squared(error)
        let spread = (0.23 + 0.11 * d) * (coarse ? 0.78 : 1)
        let alignment = 1 - Self.ease((distance / (spread * spread) - 0.18) / 0.82)
        let flash = alignment * exp2(-distance * (coarse ? 360 : 240))
        let reflection = pulse * (0.35 + 0.78 * alignment) * (0.20 + 1.75 * peak + 1.24 * flash)
        return SIMD2(shape * area * relief * reflection, max(flash, peak * 0.8) * 0.5)
    }

    /// Premultiplied linear RGB and coverage, independent of pigment density.
    func coat(uv: SIMD2<Float>, width: Float, light: Float, shine: Float,
              intensity: Float, innerGate: () -> Float) -> SIMD4<Float> {
        let power = light * min(max(intensity, 0), 4) / 3
        guard power > 0 else { return .zero }
        let hue = tint(uv)
        let grain = LipTextureNoise.value(gridX: uv.x * 96, gridY: uv.y * 48)
        let body = power * (0.009 + 0.003 * grain + 0.035 * shine)
        let pearl = mix(hue, SIMD3(1, 0.83, 0.87), t: 0.20)
        var layer = SIMD4(pearl * body, body)
        let fine = facet(uv: uv, width: width, coarse: false)
        let accent = facet(uv: uv, width: width, coarse: true)
        guard fine.x + accent.x > 0 else { return layer }
        let gate = innerGate() * 0.85
        for facet in [fine, accent] where facet.x > 0 {
            let alpha = min(0.88, facet.x * power) * gate
            let color = mix(hue, SIMD3(repeating: 1), t: facet.y)
            layer = SIMD4(color * alpha, alpha) + layer * (1 - alpha)
        }
        return layer
    }
}
