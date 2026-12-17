import Foundation

@main
enum LipLinerCheck {
    static func main() {
        func stroke(lower: Bool, at arc: CGFloat) -> LipLinerStroke {
            LipLinerStroke(lower: lower, arc: arc, length: 200)
        }

        let bow = stroke(lower: false, at: 80)
        let upperSide = stroke(lower: false, at: 40)
        let bottom = stroke(lower: true, at: 100)
        let lowerSide = stroke(lower: true, at: 40)
        let peak: CGFloat = 1.35
        precondition(bow.coverage(inwardDistance: peak) > upperSide.coverage(inwardDistance: peak))
        precondition(bottom.coverage(inwardDistance: peak) < lowerSide.coverage(inwardDistance: peak))
        precondition(bottom.coverage(inwardDistance: 12) > lowerSide.coverage(inwardDistance: 12))
        precondition(bow.coverage(inwardDistance: 15) < upperSide.coverage(inwardDistance: 15))

        let outset = LipLinerStroke.lowerReferenceOutset
        precondition(peak > outset && outset + LipLinerStroke.maximumOutwardEdge < 3)
        precondition(bottom.coverage(inwardDistance: outset - 3) == 0)
        precondition(bottom.coverage(inwardDistance: peak) > bottom.coverage(inwardDistance: outset))

        for lower in [true, false] {
            for arc in stride(from: CGFloat(0), through: 100, by: 2) {
                let left = stroke(lower: lower, at: arc)
                let right = stroke(lower: lower, at: 200 - arc)
                precondition(left.innerFade(distance: 0) == 0 && left.innerFade(distance: 5) == 1)
                for step in -30...180 {
                    let distance = CGFloat(step) / 10
                    let alpha = left.coverage(inwardDistance: distance)
                    precondition(alpha.isFinite && alpha >= 0 && alpha * 1.08 <= 1)
                    precondition(abs(alpha - right.coverage(inwardDistance: distance)) < 1e-6)
                    if arc == 0 || distance <= -2 || distance >= 17 {
                        precondition(alpha == 0)
                    }
                }
            }
        }

        var minimum: CGFloat = 1
        var maximum: CGFloat = 1
        for x in 20...204 {
            func transfer(height: Float) -> CGFloat {
                let scale = height / 112
                return LipLinerStroke.waxTransfer(
                    u: (Float(x) + 0.5) * scale / (2 * height),
                    v: 18.5 * scale / height
                )
            }
            let value = transfer(height: 112)
            precondition(value == transfer(height: 112))
            precondition(abs(value - transfer(height: 128)) < 0.00001)
            precondition((0.92...1.08).contains(value))
            minimum = min(minimum, value)
            maximum = max(maximum, value)
        }
        precondition(minimum < 0.97 && maximum > 1.03)
        print("PASS: liner pressure, falloff, corners, mouth fade and UV-stable wax grain")
    }
}
