import SwiftUI

struct ContentView: View {
    private enum MakeupTool: String, CaseIterable, Identifiable {
        case lipstick = "Помада"
        case lipLiner = "Карандаш"
        case blush = "Румяна"

        var id: String { rawValue }
    }

    private struct LipShade: Identifiable {
        /// Temporary catalogue identifier for the shade/SKU.
        let productID: String
        let name: String
        let color: LipstickColor

        var id: String { productID }
    }

    private struct LipProduct: Identifiable {
        let id: String
        let placeholderNumber: Int
        let name: String
        let productType: LipProductType
        let finish: LipFinish
        let density: LipstickDensity
        let texture: LipstickTexture
        let materialProfile: LipMaterialProfile
        let shades: [LipShade]

        init(
            id: String,
            placeholderNumber: Int,
            name: String,
            productType: LipProductType = .lipstick,
            finish: LipFinish,
            density: LipstickDensity,
            texture: LipstickTexture,
            materialProfile: LipMaterialProfile? = nil,
            shades: [LipShade]
        ) {
            self.id = id
            self.placeholderNumber = placeholderNumber
            self.name = name
            self.productType = productType
            self.finish = finish
            self.density = density
            self.texture = texture
            self.materialProfile = materialProfile ?? .standard(
                finish: finish,
                density: density,
                texture: texture
            )
            self.shades = shades
        }
    }

    private struct LinerShade: Identifiable {
        let productID: String
        let name: String
        let color: UIColor

        var id: String { productID }
    }

    private struct LinerProduct: Identifiable {
        let id: String
        let placeholderNumber: Int
        let name: String
        let shades: [LinerShade]
    }

    private struct BlushShade: Identifiable {
        let productID: String
        let name: String
        let color: BlushColor

        var id: String { productID }
    }

    private struct BlushProduct: Identifiable {
        let id: String
        let placeholderNumber: Int
        let name: String
        let finish: BlushFinish
        let density: BlushDensity
        let shades: [BlushShade]
    }

    @State private var isFaceDetected = false
    @State private var selectedTool: MakeupTool = .lipstick
    @State private var selectedProductIndex = 0
    @State private var selectedShadeIndex = 0
    @State private var isShowingLipProductDetails = false
    @State private var selectedLinerProductIndex = 0
    @State private var selectedLinerShadeIndex = 0
    @State private var isShowingLinerProductDetails = false
    @State private var selectedBlushProductIndex = 0
    @State private var selectedBlushShadeIndex = 0
    @State private var isShowingBlushProductDetails = false
    // Real lipstick never fully replaces the captured lip colour. Start with
    // a translucent layer and keep a little camera detail even at the upper
    // end of the user control.
    @State private var lipstickOpacity = 1.0
    @State private var linerOpacity = 0.53
    @State private var blushOpacity = 0.8
    @State private var isShowingOriginal = false
#if DEBUG
    @State private var lipShadingDebugMode: LipShadingDebugMode = .off
    @State private var showsLandmarks = false
#endif

    private let lipProducts: [LipProduct] = [
        LipProduct(
            id: "guerlain-rouge-g-satin",
            placeholderNumber: 1,
            name: "Guerlain Rouge G Satin",
            finish: .satin,
            density: .medium,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1001-131",
                    name: "131",
                    color: LipstickColor(sourceSRGBHex: 0xD07266)
                ),
                LipShade(
                    productID: "VM-1001-518",
                    name: "518",
                    color: LipstickColor(sourceSRGBHex: 0xE16468)
                ),
                LipShade(
                    productID: "VM-1001-006",
                    name: "06",
                    color: LipstickColor(sourceSRGBHex: 0xBC4F52)
                )
            ]
        ),
        LipProduct(
            
            id: "dior-rouge-dior-satin",
            placeholderNumber: 2,
            name: "Dior Rouge Dior Satin",
            finish: .satin,
            density: .high,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1002-999",
                    name: "999",
                    color: LipstickColor(sourceSRGBHex: 0xB8202D)
                )
            ]
        ),
        LipProduct(
            id: "guerlain-rouge-g-velvet",
            placeholderNumber: 3,
            name: "Guerlain Rouge G Velvet",
            finish: .matte,
            density: .high,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1003-770",
                    name: "770",
                    color: LipstickColor(sourceSRGBHex: 0xB90E2E)
                ),
                LipShade(
                    productID: "VM-1003-360",
                    name: "360",
                    color: LipstickColor(sourceSRGBHex: 0xAB5244)
                )
            ]
        ),
        LipProduct(
            id: "mac-powder-kiss",
            placeholderNumber: 4,
            name: "MAC Powder Kiss",
            finish: .matte,
            density: .high,
            texture: .mousse,
            shades: [
                LipShade(
                    productID: "VM-1004-BL",
                    name: "Burning Love",
                    color: LipstickColor(sourceSRGBHex: 0x7E1331)
                ),
                LipShade(
                    productID: "VM-1004-BL",
                    name: "Burning Love ЗЯ",
                    color: LipstickColor(sourceSRGBHex: 0x7A2B40)
                ),
                
                LipShade(
                    productID: "VM-1004-MM",
                    name: "Marrakeshmere",
                    color: LipstickColor(sourceSRGBHex: 0x8B302B)
                ),
                
                LipShade(
                    productID: "VM-1004-MM",
                    name: "Marrakeshmere ЗЯ",
                    color: LipstickColor(sourceSRGBHex: 0x853832)
                ),
            ]
        ),
        LipProduct(
            id: "mac-satin-lipstick",
            placeholderNumber: 5,
            name: "MAC Satin Lipstick",
            finish: .satin,
            density: .medium,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1005-BRV",
                    name: "Brave",
                    color: LipstickColor(sourceSRGBHex: 0xB44255)
                )
            ]
        ),
        
        LipProduct(
            id: "bobby-brown-satin-lipstick",
            placeholderNumber: 5,
            name: "Bobby Brown Satin Lipstick",
            finish: .satin,
            density: .medium,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1005-BB",
                    name: "Brave",
                    color: LipstickColor(sourceSRGBHex: 0x87473F)
                )
            ]
        ),
        
        LipProduct(
            id: "nrav-lipstick",
            placeholderNumber: 5,
            name: "Nrav Lipstick",
            finish: .matte,
            density: .high,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1005-BB",
                    name: "05 Бежевыый",
                    color: LipstickColor(sourceSRGBHex: 0xD68B79)
                )
            ]
        ),
        
        LipProduct(
            id: "estee-lauder-satin-lipstick",
            placeholderNumber: 5,
            name: "Estee Lauder Satin Lipstick",
            finish: .satin,
            density: .high,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1005-EL",
                    name: "340",
                    color: LipstickColor(sourceSRGBHex: 0xBA273A)
                )
            ]
        ),
        
        LipProduct(
            id: "kilian-matte-lipstick",
            placeholderNumber: 5,
            name: "Kilian Paris Matte Lipstick",
            finish: .matte,
            density: .high,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1005-KP",
                    name: "240",
                    color: LipstickColor(sourceSRGBHex: 0x8E212D)
                )
            ]
        ),

        LipProduct(
            id: "make-up-factory-satin-lipstick",
            placeholderNumber: 5,
            name: "Make Up Factory Satin Lipstick",
            finish: .satin,
            density: .medium,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1005-MF",
                    name: "100",
                    color: LipstickColor(sourceSRGBHex: 0xDC8367)
                )
            ]
        ),
        
        LipProduct(
            id: "clarins-satin-lipstick",
            placeholderNumber: 6,
            name: "Clarins Satin Lipstick",
            finish: .satin,
            density: .medium,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1006-705S",
                    name: "705S",
                    color: LipstickColor(sourceSRGBHex: 0xA34545)
                )
            ]
        ),
        LipProduct(
            id: "clarins-lip-gloss",
            placeholderNumber: 7,
            name: "Clarins Lip Gloss",
            finish: .gloss,
            density: .low,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1007-001",
                    name: "01",
                    color: LipstickColor(sourceSRGBHex: 0xE39294)
                )
            ]
        ),

        LipProduct(
            id: "dior-lip-gloss",
            placeholderNumber: 8,
            name: "Dior Lip Gloss Addict",
            finish: .gloss,
            density: .low,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1008-006",
                    name: "006",
                    color: LipstickColor(sourceSRGBHex: 0xA74C89)
                ),
                LipShade(
                    productID: "VM-1008-012",
                    name: "012",
                    color: LipstickColor(sourceSRGBHex: 0xBC6065)
                )
            ]
        ),

        LipProduct(
            id: "dior-lip-gloss-creamy",
            placeholderNumber: 9,
            name: "Dior Lip Gloss",
            finish: .gloss,
            density: .low,
            texture: .creamy,
            shades: [
                LipShade(
                    productID: "VM-1008-040",
                    name: "040",
                    color: LipstickColor(sourceSRGBHex: 0xA52D3C)
                ),
                LipShade(
                    productID: "VM-1008-004",
                    name: "004",
                    color: LipstickColor(sourceSRGBHex: 0xEB8571)
                )
            ]
        ),
        
        LipProduct(
            id: "shik-lip-gloss",
            placeholderNumber: 10,
            name: "Shik Lip Gloss Care",
            finish: .gloss,
            density: .low,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1008-008",
                    name: "08",
                    color: LipstickColor(sourceSRGBHex: 0x371A12)
                )
            ]
        ),
        
        LipProduct(
            id: "make-up-forever-lip-gloss",
            placeholderNumber: 11,
            name: "Make Up Forever Lip Gloss",
            finish: .gloss,
            density: .low,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1008-006",
                    name: "06",
                    color: LipstickColor(sourceSRGBHex: 0xBE7C6E)
                )
            ]
        ),
        
        LipProduct(
            id: "shik-lip-gloss-balm",
            placeholderNumber: 12,
            name: "Shik Total repair Balm",
            finish: .gloss,
            density: .low,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1008-001",
                    name: "01",
                    color: LipstickColor(sourceSRGBHex: 0xF7C8BE)
                ),
                LipShade(
                    productID: "VM-1008-002",
                    name: "02",
                    color: LipstickColor(sourceSRGBHex: 0xAF584F)
                ),
                LipShade(
                    productID: "VM-1008-005",
                    name: "05",
                    color: LipstickColor(sourceSRGBHex: 0x2E0201)
                ),
            ]
        ),
        
        LipProduct(
            id: "love-generation-lip-gloss",
            placeholderNumber: 11,
            name: "Love Generation Lip Gloss Wet Dream",
            finish: .gloss,
            density: .low,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1009-006",
                    name: "06",
                    color: LipstickColor(sourceSRGBHex: 0xB0453D)
                )
            ]
        ),

        LipProduct(
            id: "influence-lip-balm",
            placeholderNumber: 12,
            name: "Influence Lipstick Balm",
            finish: .gloss,
            density: .medium,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1009-014",
                    name: "14",
                    color: LipstickColor(sourceSRGBHex: 0x90372B)
                )
            ]
        ),

        LipProduct(
            id: "guerlain-bee-glow",
            placeholderNumber: 13,
            name: "GUERLAIN, kiss bee glow oil",
            finish: .oil,
            density: .low,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1009-309",
                    name: "309",
                    color: LipstickColor(sourceSRGBHex: 0xEE6563)
                ),

                LipShade(
                    productID: "VM-1009-775",
                    name: "775",
                    color: LipstickColor(sourceSRGBHex: 0xF50F14)
                )
            ]
        ),

        LipProduct(
            id: "ok-beauty-tint",
            placeholderNumber: 14,
            name: "OK Beauty",
            finish: .tint,
            density: .medium,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1009-234",
                    name: "Valkyrie",
                    color: LipstickColor(sourceSRGBHex: 0x78293D)
                ),
                LipShade(
                    productID: "VM-1009-235",
                    name: "Safari",
                    color: LipstickColor(sourceSRGBHex: 0xD78385)
                )
            ]
        ),
        LipProduct(
            id: "dior-shimmer",
            placeholderNumber: 15,
            name: "Блеск-плампер Dior Addict",
            finish: .shimmer,
            density: .medium,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1015-045",
                    name: "045 Ореховый шиммер",
                    color: LipstickColor(sourceSRGBHex: 0xA6593F)
                )
            ]
        ),
        
        LipProduct(
            id: "loreal-lip",
            placeholderNumber: 15,
            name: "Сатиновая помада Loreal Paris",
            finish: .satin,
            density: .high,
            texture: .liquid,
            shades: [
                LipShade(
                    productID: "VM-1015-412",
                    name: "412",
                    color: LipstickColor(sourceSRGBHex: 0x7D0308)
                )
            ]
        ),
    ]

    private let linerProducts: [LinerProduct] = [
        LinerProduct(
            id: "divage-lip-pencil",
            placeholderNumber: 1,
            name: "Divage Lip Pencil",
            shades: [
                LinerShade(
                    productID: "VM-LP-1001-RW",
                    name: "09 Терракотовый",
                    color: UIColor(red: 132/255, green: 63/255, blue: 51/255, alpha: 1)
                ),
                LinerShade(
                    productID: "VM-LP-1001-WN",
                    name: "Тёплый нюд",
                    color: UIColor(red: 148/255, green: 27/255, blue: 43/255, alpha: 1)
                )
            ]
        ),
        LinerProduct(
            id: "vivienne-sabo-lip-pencil",
            placeholderNumber: 2,
            name: "Vivienne Sabo гелевый",
            shades: [
                LinerShade(
                    productID: "VM-LP-1002-TR",
                    name: "03 Холодный нюд",
                    color: UIColor(red: 197/255, green: 131/255, blue: 148/255, alpha: 1)
                )
            ]
        )
    ]

    private let blushProducts: [BlushProduct] = [
        BlushProduct(
            id: "blush-matte-medium", placeholderNumber: 2, name: "Матовые · средние",
            finish: .matte, density: .medium,
            shades: [
                BlushShade(productID: "VM-BL-201", name: "Нежный розовый", color: BlushColor(sourceSRGBHex: 0xE98C9B)),
                BlushShade(productID: "VM-BL-202", name: "Персиковый", color: BlushColor(sourceSRGBHex: 0xED967C)),
                BlushShade(productID: "VM-BL-203", name: "Пыльная роза", color: BlushColor(sourceSRGBHex: 0xBF7381)),
                BlushShade(productID: "VM-BL-204", name: "Коралловый", color: BlushColor(sourceSRGBHex: 0xE37970))
            ]
        ),
        BlushProduct(
            id: "blush-matte-strong", placeholderNumber: 3, name: "Матовые · насыщенные",
            finish: .matte, density: .strong,
            shades: [
                BlushShade(productID: "VM-BL-301", name: "Нежный розовый", color: BlushColor(sourceSRGBHex: 0xE98C9B)),
                BlushShade(productID: "VM-BL-302", name: "Персиковый", color: BlushColor(sourceSRGBHex: 0xED967C)),
                BlushShade(productID: "VM-BL-303", name: "Пыльная роза", color: BlushColor(sourceSRGBHex: 0xBF7381)),
                BlushShade(productID: "VM-BL-304", name: "Коралловый", color: BlushColor(sourceSRGBHex: 0xE37970))
            ]
        ),
        BlushProduct(
            id: "blush-radiant-weak", placeholderNumber: 4, name: "Сияющие · лёгкие",
            finish: .radiant, density: .weak,
            shades: [
                BlushShade(productID: "VM-BL-401", name: "Нежный розовый", color: BlushColor(sourceSRGBHex: 0xE98C9B)),
                BlushShade(productID: "VM-BL-402", name: "Персиковый", color: BlushColor(sourceSRGBHex: 0xED967C)),
                BlushShade(productID: "VM-BL-403", name: "Пыльная роза", color: BlushColor(sourceSRGBHex: 0xBF7381)),
                BlushShade(productID: "VM-BL-404", name: "Коралловый", color: BlushColor(sourceSRGBHex: 0xE37970))
            ]
        ),
        BlushProduct(
            id: "blush-radiant-medium", placeholderNumber: 5, name: "SHIKstudio Tender Touch",
            finish: .radiant, density: .medium,
            shades: [
                BlushShade(productID: "VM-BL-501", name: "02 Fusion", color: BlushColor(sourceSRGBHex: 0xC27571)),
            ]
        ),
        BlushProduct(
            id: "blush-radiant-strong", placeholderNumber: 6, name: "Сияющие · насыщенные",
            finish: .radiant, density: .strong,
            shades: [
                BlushShade(productID: "VM-BL-601", name: "Нежный розовый", color: BlushColor(sourceSRGBHex: 0xE98C9B)),
                BlushShade(productID: "VM-BL-602", name: "Персиковый", color: BlushColor(sourceSRGBHex: 0xED967C)),
                BlushShade(productID: "VM-BL-603", name: "Пыльная роза", color: BlushColor(sourceSRGBHex: 0xBF7381)),
                BlushShade(productID: "VM-BL-604", name: "Коралловый", color: BlushColor(sourceSRGBHex: 0xE37970))
            ]
        )
    ]

    var body: some View {
        ZStack {
            FaceTrackingView(
                isFaceDetected: $isFaceDetected,
                showsLandmarks: currentShowsLandmarks,
                lipColor: selectedLipShade.color,
                lipOpacity: isShowingOriginal ? 0 : lipstickOpacity,
                lipFinish: selectedLipProduct.finish,
                lipDensity: selectedLipProduct.density,
                lipTexture: selectedLipProduct.texture,
                lipMaterialProfile: selectedLipProduct.materialProfile,
                lipShadingDebugMode: currentLipShadingDebugMode,
                linerColor: selectedLinerShade.color,
                linerOpacity: isShowingOriginal ||
                    currentLipShadingDebugMode != .off ? 0 : linerOpacity,
                blushStyle: BlushStyle(
                    color: selectedBlushShade.color,
                    density: selectedBlushProduct.density,
                    finish: selectedBlushProduct.finish,
                    opacity: isShowingOriginal ? 0 : blushOpacity
                )
            )
            .ignoresSafeArea()

            VStack {
                HStack(spacing: 10) {
                    HStack(spacing: 8) {
                        Circle()
                            .fill(isFaceDetected ? .green : .red)
                            .frame(width: 10, height: 10)
                        Text(isFaceDetected ? "Лицо обнаружено" : "Наведите камеру на лицо")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.white)
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 8)
                    .background(.black.opacity(0.6))
                    .clipShape(Capsule())

                    Spacer(minLength: 0)

                    Button {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            isShowingOriginal.toggle()
                        }
                    } label: {
                        Label(
                            "Оригинал",
                            systemImage: isShowingOriginal ? "eye.fill" : "eye"
                        )
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(isShowingOriginal ? .black : .white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(
                            isShowingOriginal ?
                                Color.white : Color.black.opacity(0.6)
                        )
                        .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(
                        isShowingOriginal ?
                            "Вернуть виртуальный макияж" :
                            "Показать оригинал без макияжа"
                    )
                    .accessibilityAddTraits(isShowingOriginal ? .isSelected : [])
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                Spacer()

                VStack(spacing: 12) {
                    Picker("Макияж", selection: $selectedTool) {
                        ForEach(MakeupTool.allCases) { tool in
                            Text(tool.rawValue).tag(tool)
                        }
                    }
                    .pickerStyle(.segmented)

                    HStack {
                        Text(activeToolTitle)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.white)
                        Spacer()
                        Text("\(Int(activeOpacity * 100))%")
                            .font(.caption2.monospacedDigit().weight(.semibold))
                            .foregroundStyle(.white.opacity(0.86))
                    }
                    .padding(.horizontal, 4)

                    Slider(value: activeOpacityBinding, in: activeOpacityRange)
                        .tint(.white)
                        .frame(maxWidth: 360)
                        .accessibilityLabel("Интенсивность \(selectedTool.rawValue.lowercased())")

#if DEBUG
                    Toggle("Landmarks MediaPipe", isOn: $showsLandmarks)
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                        .tint(.cyan)
                        .accessibilityHint(
                            "Голубые точки показывают лицо, жёлтые — сырые губы MediaPipe, розовые — контур, переданный в рендерер"
                        )

                    if showsLandmarks {
                        HStack(spacing: 10) {
                            debugLegendItem(color: .cyan, title: "лицо")
                            debugLegendItem(color: .yellow, title: "raw lips")
                            debugLegendItem(color: .pink, title: "render")
                        }
                            .font(.caption2.monospaced().weight(.semibold))
                            .foregroundStyle(.white)
                    }

                    if selectedTool == .lipstick {
                        Toggle(
                            "Карта собственной светотени",
                            isOn: Binding(
                                get: {
                                    lipShadingDebugMode == .capturedShape
                                },
                                set: { isEnabled in
                                    lipShadingDebugMode = isEnabled ?
                                        .capturedShape : .off
                                }
                            )
                        )
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.white)
                        .tint(.yellow)
                        .accessibilityHint(
                            "Показывает яркость камеры, которой любой финиш окрашивает каждый участок губ"
                        )
                    }
#endif

                    if selectedTool == .lipstick {
                        lipstickProductAndShadePicker
                    } else if selectedTool == .lipLiner {
                        linerProductAndShadePicker
                    } else {
                        blushProductAndShadePicker
                    }
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 14)
                .background(.ultraThinMaterial)
                .clipShape(RoundedRectangle(cornerRadius: 20))
                .padding(.horizontal, 16)
                .padding(.bottom, 40)
            }
        }
    }

    @ViewBuilder
    private var lipstickProductAndShadePicker: some View {
        if isShowingLipProductDetails {
            selectedLipProductPicker
                .transition(.opacity.combined(with: .move(edge: .trailing)))
        } else {
            lipProductCatalog
                .transition(.opacity.combined(with: .move(edge: .leading)))
        }
    }

    private var lipProductCatalog: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Продукты для губ")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.white.opacity(0.72))
                .padding(.horizontal, 4)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 14) {
                    ForEach(lipProducts.indices, id: \.self) { index in
                        let product = lipProducts[index]
                        Button {
                            withAnimation(.easeInOut(duration: 0.2)) {
                                selectedProductIndex = index
                                selectedShadeIndex = 0
                                isShowingLipProductDetails = true
                            }
                        } label: {
                            lipProductTile(
                                product,
                                isSelected: selectedProductIndex == index
                            )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(
                            "\(product.productType.displayName) \(product.name), \(product.finish.displayName), плотность \(product.density.displayName.lowercased()), текстура \(product.texture.displayName.lowercased())"
                        )
                        .accessibilityAddTraits(
                            selectedProductIndex == index ? .isSelected : []
                        )
                    }
                }
                .padding(.horizontal, 4)
                .padding(.vertical, 3)
            }
        }
    }

    private var selectedLipProductPicker: some View {
        HStack(alignment: .top, spacing: 10) {
            Button {
                withAnimation(.easeInOut(duration: 0.2)) {
                    isShowingLipProductDetails = false
                }
            } label: {
                Image(systemName: "chevron.left")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(width: 30, height: 30)
                    .background(.black.opacity(0.32))
                    .clipShape(Circle())
                    .overlay(
                        Circle().strokeBorder(.white.opacity(0.50), lineWidth: 1)
                    )
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Вернуться к списку продуктов для губ")
            .padding(.top, 7)

            lipProductTile(selectedLipProduct, isSelected: true)

            Rectangle()
                .fill(.white.opacity(0.20))
                .frame(width: 1, height: 76)
                .padding(.horizontal, 2)

            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("Оттенки")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.white.opacity(0.72))
                    Spacer(minLength: 8)
                    Text("ID: \(selectedLipShade.productID)")
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.62))
                        .lineLimit(1)
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 12) {
                        ForEach(selectedLipProduct.shades.indices, id: \.self) { index in
                            let shade = selectedLipProduct.shades[index]
                            Button {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    selectedShadeIndex = index
                                }
                            } label: {
                                VStack(spacing: 5) {
                                    Circle()
                                        .fill(Color(shade.color.uiColor))
                                        .frame(width: 40, height: 40)
                                        .overlay(alignment: .topLeading) {
                                            if selectedLipProduct.finish == .shimmer {
                                                Capsule()
                                                    .fill(LinearGradient(
                                                        colors: [
                                                            Color(red: 1, green: 0.86, blue: 0.72),
                                                            Color(red: 0.86, green: 0.79, blue: 1)
                                                        ],
                                                        startPoint: .leading,
                                                        endPoint: .trailing
                                                    ))
                                                    .frame(width: 19, height: 5)
                                                    .rotationEffect(.degrees(-24))
                                                    .offset(x: 8, y: 8)
                                            } else if selectedLipProduct.finish.isWet {
                                                Capsule()
                                                    .fill(.white.opacity(0.68))
                                                    .frame(width: 17, height: 6)
                                                    .rotationEffect(.degrees(-24))
                                                    .offset(x: 8, y: 8)
                                                if selectedLipProduct.finish == .oil {
                                                    Capsule()
                                                        .fill(.white.opacity(0.52))
                                                        .frame(width: 10, height: 4)
                                                        .rotationEffect(.degrees(-24))
                                                        .offset(x: 20, y: 19)
                                                }
                                            }
                                        }
                                        .overlay(
                                            Circle().strokeBorder(
                                                .white,
                                                lineWidth: selectedShadeIndex == index ? 3 : 0
                                            )
                                        )
                                        .scaleEffect(selectedShadeIndex == index ? 1.08 : 1)

                                    Text(shade.name)
                                        .font(.caption2.weight(
                                            selectedShadeIndex == index ? .semibold : .regular
                                        ))
                                        .foregroundStyle(.white.opacity(
                                            selectedShadeIndex == index ? 1 : 0.78
                                        ))
                                        .lineLimit(1)

                                    Text(shade.productID)
                                        .font(.system(size: 8, design: .monospaced))
                                        .foregroundStyle(.white.opacity(0.56))
                                        .lineLimit(1)
                                }
                                .frame(width: 88)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(
                                "Оттенок \(shade.name), ID товара \(shade.productID)"
                            )
                            .accessibilityAddTraits(
                                selectedShadeIndex == index ? .isSelected : []
                            )
                        }
                    }
                    .padding(.horizontal, 3)
                    .padding(.vertical, 3)
                }
            }
        }
    }

    private func lipProductTile(_ product: LipProduct,
                                isSelected: Bool) -> some View {
        VStack(spacing: 6) {
            Circle()
                .fill(isSelected ? Color.white : Color.black.opacity(0.32))
                .frame(width: 44, height: 44)
                .overlay {
                    Text("\(product.placeholderNumber)")
                        .font(.headline.monospacedDigit().weight(.bold))
                        .foregroundStyle(isSelected ? .black : .white)
                }
                .overlay(
                    Circle().strokeBorder(
                        .white.opacity(0.88),
                        lineWidth: isSelected ? 3 : 1
                    )
                )

            Text(product.name)
                .font(.caption2.weight(isSelected ? .semibold : .regular))
                .foregroundStyle(.white.opacity(isSelected ? 1 : 0.76))
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .minimumScaleFactor(0.70)
                .frame(width: 96, height: 28, alignment: .top)
        }
    }

    @ViewBuilder
    private var blushProductAndShadePicker: some View {
        if isShowingBlushProductDetails {
            selectedBlushProductPicker
                .transition(.opacity.combined(with: .move(edge: .trailing)))
        } else {
            blushProductCatalog
                .transition(.opacity.combined(with: .move(edge: .leading)))
        }
    }

    private var blushProductCatalog: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Продукты для щёк")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.white.opacity(0.72))
                .padding(.horizontal, 4)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 14) {
                    ForEach(blushProducts.indices, id: \.self) { index in
                        let product = blushProducts[index]
                        Button {
                            withAnimation(.easeInOut(duration: 0.2)) {
                                selectedBlushProductIndex = index
                                selectedBlushShadeIndex = 0
                                isShowingBlushProductDetails = true
                            }
                        } label: {
                            blushProductTile(product, isSelected: selectedBlushProductIndex == index)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(
                            "Румяна \(product.name), \(product.finish.displayName.lowercased()) финиш, плотность \(product.density.displayName.lowercased())"
                        )
                        .accessibilityAddTraits(selectedBlushProductIndex == index ? .isSelected : [])
                    }
                }
                .padding(.horizontal, 4)
                .padding(.vertical, 3)
            }
        }
    }

    private var selectedBlushProductPicker: some View {
        HStack(alignment: .top, spacing: 10) {
            Button {
                withAnimation(.easeInOut(duration: 0.2)) {
                    isShowingBlushProductDetails = false
                }
            } label: {
                Image(systemName: "chevron.left")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(width: 30, height: 30)
                    .background(.black.opacity(0.32))
                    .clipShape(Circle())
                    .overlay(
                        Circle().strokeBorder(.white.opacity(0.50), lineWidth: 1)
                    )
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Вернуться к списку продуктов для щёк")
            .padding(.top, 7)

            blushProductTile(selectedBlushProduct, isSelected: true)

            Rectangle()
                .fill(.white.opacity(0.20))
                .frame(width: 1, height: 76)
                .padding(.horizontal, 2)

            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("Оттенки")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.white.opacity(0.72))
                    Spacer(minLength: 8)
                    Text("ID: \(selectedBlushShade.productID)")
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.62))
                        .lineLimit(1)
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 12) {
                        ForEach(selectedBlushProduct.shades.indices, id: \.self) { index in
                            let shade = selectedBlushProduct.shades[index]
                            Button {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    selectedBlushShadeIndex = index
                                }
                            } label: {
                                VStack(spacing: 5) {
                                    Circle()
                                        .fill(Color(shade.color.uiColor))
                                        .frame(width: 40, height: 40)
                                        .overlay(alignment: .topLeading) {
                                            if selectedBlushProduct.finish == .radiant {
                                                Capsule()
                                                    .fill(.white.opacity(0.7))
                                                    .frame(width: 17, height: 5)
                                                    .rotationEffect(.degrees(-24))
                                                    .offset(x: 8, y: 8)
                                            }
                                        }
                                        .overlay(
                                            Circle().strokeBorder(
                                                .white,
                                                lineWidth: selectedBlushShadeIndex == index ? 3 : 0
                                            )
                                        )
                                        .scaleEffect(selectedBlushShadeIndex == index ? 1.08 : 1)

                                    Text(shade.name)
                                        .font(.caption2.weight(selectedBlushShadeIndex == index ? .semibold : .regular))
                                        .foregroundStyle(.white.opacity(selectedBlushShadeIndex == index ? 1 : 0.78))
                                        .lineLimit(1)

                                    Text(shade.productID)
                                        .font(.system(size: 8, design: .monospaced))
                                        .foregroundStyle(.white.opacity(0.56))
                                        .lineLimit(1)
                                }
                                .frame(width: 88)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Оттенок \(shade.name), ID товара \(shade.productID)")
                            .accessibilityAddTraits(selectedBlushShadeIndex == index ? .isSelected : [])
                        }
                    }
                    .padding(.horizontal, 3)
                    .padding(.vertical, 3)
                }
            }
        }
    }

    private func blushProductTile(_ product: BlushProduct, isSelected: Bool) -> some View {
        VStack(spacing: 6) {
            Circle()
                .fill(isSelected ? Color.white : Color.black.opacity(0.32))
                .frame(width: 44, height: 44)
                .overlay {
                    Text("\(product.placeholderNumber)")
                        .font(.headline.monospacedDigit().weight(.bold))
                        .foregroundStyle(isSelected ? .black : .white)
                }
                .overlay(
                    Circle().strokeBorder(.white.opacity(0.88), lineWidth: isSelected ? 3 : 1)
                )

            Text(product.name)
                .font(.caption2.weight(isSelected ? .semibold : .regular))
                .foregroundStyle(.white.opacity(isSelected ? 1 : 0.76))
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .minimumScaleFactor(0.70)
                .frame(width: 96, height: 28, alignment: .top)
        }
    }

    @ViewBuilder
    private var linerProductAndShadePicker: some View {
        if isShowingLinerProductDetails {
            selectedLinerProductPicker
                .transition(.opacity.combined(with: .move(edge: .trailing)))
        } else {
            linerProductCatalog
                .transition(.opacity.combined(with: .move(edge: .leading)))
        }
    }

    private var linerProductCatalog: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Карандаши для губ")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.white.opacity(0.72))
                .padding(.horizontal, 4)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 14) {
                    ForEach(linerProducts.indices, id: \.self) { index in
                        let product = linerProducts[index]
                        Button {
                            withAnimation(.easeInOut(duration: 0.2)) {
                                selectedLinerProductIndex = index
                                selectedLinerShadeIndex = 0
                                isShowingLinerProductDetails = true
                            }
                        } label: {
                            linerProductTile(
                                product,
                                isSelected: selectedLinerProductIndex == index
                            )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Карандаш для губ \(product.name)")
                        .accessibilityAddTraits(
                            selectedLinerProductIndex == index ? .isSelected : []
                        )
                    }
                }
                .padding(.horizontal, 4)
                .padding(.vertical, 3)
            }
        }
    }

    private var selectedLinerProductPicker: some View {
        HStack(alignment: .top, spacing: 10) {
            Button {
                withAnimation(.easeInOut(duration: 0.2)) {
                    isShowingLinerProductDetails = false
                }
            } label: {
                Image(systemName: "chevron.left")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(width: 30, height: 30)
                    .background(.black.opacity(0.32))
                    .clipShape(Circle())
                    .overlay(
                        Circle().strokeBorder(.white.opacity(0.50), lineWidth: 1)
                    )
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Вернуться к списку карандашей для губ")
            .padding(.top, 7)

            linerProductTile(selectedLinerProduct, isSelected: true)

            Rectangle()
                .fill(.white.opacity(0.20))
                .frame(width: 1, height: 76)
                .padding(.horizontal, 2)

            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("Оттенки")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.white.opacity(0.72))
                    Spacer(minLength: 8)
                    Text("ID: \(selectedLinerShade.productID)")
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.62))
                        .lineLimit(1)
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 12) {
                        ForEach(selectedLinerProduct.shades.indices, id: \.self) { index in
                            let shade = selectedLinerProduct.shades[index]
                            Button {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    selectedLinerShadeIndex = index
                                }
                            } label: {
                                VStack(spacing: 5) {
                                    Circle()
                                        .fill(Color(shade.color))
                                        .frame(width: 40, height: 40)
                                        .overlay(
                                            Circle().strokeBorder(
                                                .white,
                                                lineWidth: selectedLinerShadeIndex == index ? 3 : 0
                                            )
                                        )
                                        .scaleEffect(selectedLinerShadeIndex == index ? 1.08 : 1)

                                    Text(shade.name)
                                        .font(.caption2.weight(
                                            selectedLinerShadeIndex == index ? .semibold : .regular
                                        ))
                                        .foregroundStyle(.white.opacity(
                                            selectedLinerShadeIndex == index ? 1 : 0.78
                                        ))
                                        .lineLimit(1)

                                    Text(shade.productID)
                                        .font(.system(size: 8, design: .monospaced))
                                        .foregroundStyle(.white.opacity(0.56))
                                        .lineLimit(1)
                                }
                                .frame(width: 88)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(
                                "Оттенок \(shade.name), ID товара \(shade.productID)"
                            )
                            .accessibilityAddTraits(
                                selectedLinerShadeIndex == index ? .isSelected : []
                            )
                        }
                    }
                    .padding(.horizontal, 3)
                    .padding(.vertical, 3)
                }
            }
        }
    }

    private func linerProductTile(_ product: LinerProduct,
                                  isSelected: Bool) -> some View {
        VStack(spacing: 6) {
            Circle()
                .fill(isSelected ? Color.white : Color.black.opacity(0.32))
                .frame(width: 44, height: 44)
                .overlay {
                    Text("\(product.placeholderNumber)")
                        .font(.headline.monospacedDigit().weight(.bold))
                        .foregroundStyle(isSelected ? .black : .white)
                }
                .overlay(
                    Circle().strokeBorder(
                        .white.opacity(0.88),
                        lineWidth: isSelected ? 3 : 1
                    )
                )

            Text(product.name)
                .font(.caption2.weight(isSelected ? .semibold : .regular))
                .foregroundStyle(.white.opacity(isSelected ? 1 : 0.76))
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .minimumScaleFactor(0.70)
                .frame(width: 96, height: 28, alignment: .top)
        }
    }

    private var selectedLipProduct: LipProduct {
        lipProducts[selectedProductIndex]
    }

    private var selectedLipShade: LipShade {
        selectedLipProduct.shades[selectedShadeIndex]
    }

    private var selectedLinerProduct: LinerProduct {
        linerProducts[selectedLinerProductIndex]
    }

    private var selectedLinerShade: LinerShade {
        selectedLinerProduct.shades[selectedLinerShadeIndex]
    }

    private var selectedBlushProduct: BlushProduct {
        blushProducts[selectedBlushProductIndex]
    }

    private var selectedBlushShade: BlushShade {
        selectedBlushProduct.shades[selectedBlushShadeIndex]
    }

    private var activeOpacity: Double {
        switch selectedTool {
        case .lipstick:
            return lipstickOpacity
        case .lipLiner:
            return linerOpacity
        case .blush:
            return blushOpacity
        }
    }

    private var currentLipShadingDebugMode: LipShadingDebugMode {
#if DEBUG
        lipShadingDebugMode
#else
        .off
#endif
    }

    private var currentShowsLandmarks: Bool {
#if DEBUG
        showsLandmarks
#else
        false
#endif
    }

#if DEBUG
    private func debugLegendItem(color: Color,
                                 title: String) -> some View {
        HStack(spacing: 3) {
            Text("●")
                .foregroundStyle(color)
            Text(title)
        }
    }
#endif

    private var activeToolTitle: String {
        switch selectedTool {
        case .lipstick:
            return "\(selectedLipProduct.productType.displayName) · \(selectedLipProduct.finish.displayName)"
        case .lipLiner:
            return "Карандаш · \(selectedLinerProduct.name)"
        case .blush:
            return "Румяна · \(selectedBlushProduct.name)"
        }
    }

    private var activeOpacityBinding: Binding<Double> {
        switch selectedTool {
        case .lipstick:
            return $lipstickOpacity
        case .lipLiner:
            return $linerOpacity
        case .blush:
            return $blushOpacity
        }
    }

    private var activeOpacityRange: ClosedRange<Double> {
        switch selectedTool {
        case .lipstick:
            return 0.40...1
        case .lipLiner:
            return 0.35...0.75
        case .blush:
            return 0.40...1
        }
    }
}
