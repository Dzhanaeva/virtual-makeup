import UIKit

enum BlushDensity: String, CaseIterable, Hashable {
    case weak
    case medium
    case strong

    var displayName: String {
        switch self {
        case .weak: return "Слабые"
        case .medium: return "Средние"
        case .strong: return "Сильные"
        }
    }

    var coverage: Double {
        switch self {
        case .weak: return 0.32
        case .medium: return 0.55
        case .strong: return 0.72
        }
    }
}

enum BlushFinish: String, CaseIterable, Hashable {
    case matte
    case radiant

    var displayName: String {
        switch self {
        case .matte: return "Матовый"
        case .radiant: return "Сияющий"
        }
    }
}

struct BlushColor: Hashable {
    let sourceSRGBHex: UInt32

    var uiColor: UIColor {
        UIColor(
            red: CGFloat((sourceSRGBHex >> 16) & 0xFF) / 255,
            green: CGFloat((sourceSRGBHex >> 8) & 0xFF) / 255,
            blue: CGFloat(sourceSRGBHex & 0xFF) / 255,
            alpha: 1
        )
    }
}

struct BlushStyle: Equatable {
    let color: BlushColor
    let density: BlushDensity
    let finish: BlushFinish
    let opacity: Double
}
