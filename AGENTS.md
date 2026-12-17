# AGENTS.md

## Source of truth

This file describes the current project conventions for coding agents and contributors.
Keep it up to date when architecture, build steps, dependencies, or project layout change.
If this file conflicts with the actual source code, Xcode project settings, or checked-in
configuration, the code and configuration win. Update this file after reconciling the mismatch.

## Project overview

Virtual Makeup is a SwiftUI iOS app for real-time virtual lipstick and lip liner preview. The app opens an
AR camera view, detects a face with MediaPipe Tasks Vision, tracks lip landmarks, builds a
SceneKit lip mesh, and renders generated lipstick and liner textures over the user's mouth.

Current core technologies:

- SwiftUI for the app shell and user controls.
- `UIViewRepresentable` bridge for `ARSCNView`.
- ARKit face tracking and SceneKit rendering for camera, face anchor, occlusion, and lip mesh.
- MediaPipe Tasks Vision `FaceLandmarker` for live lip landmark detection.
- Metal for camera-aware lipstick colour, linear-RGB light and
  shadow processing with sRGB input/output, texture preservation, a temporally stabilized
  camera-derived shine mask, and the feathered lip alpha mask; the legacy CPU compositor is
  fallback-only and follows the same colour-space and material-signal contract.
- CocoaPods for `MediaPipeTasksVision`.
- Bundled model/assets: `face_landmarker.task`, `face_model_with_iris.obj`, and
  `Assets.xcassets`.
- `ml-training/` for an optional future commercial-safe, lip-only CoreML model training and
  export workflow. No CoreML segmentation model is currently bundled or executed at runtime.

## Important files

- `Virtual Makeup/Virtual_MakeupApp.swift`: SwiftUI app entry point.
- `Virtual Makeup/ContentView.swift`: top-level UI, face detection status, explicit lipstick
  and blush product/shade catalogues, and the temporary lip liner catalogue. Blush products
  own their shade IDs, finish, and density instead of being generated from finish/density pairs.
- `Virtual Makeup/FaceTrackingView.swift`: SwiftUI/`ARSCNView` bridge. Requests
  30 FPS rendering and assigns ARSession callbacks to a dedicated serial queue.
- `Virtual Makeup/FaceTrackingCoordinator.swift`: ARKit and MediaPipe callback orchestration,
  tracking state, smoothing, prediction, and render request scheduling. Gloss, oil, satin, and shimmer
  can refresh camera reflections from newer AR frames between accepted landmark contours;
  `textureQueue` prepares the frame and coalesces pending reflection requests.
  On Metal, reserve submitted frames for the matching contour texture. Allow
  intermediate reflections on rate-limited frames under nominal or fair thermal
  conditions. Check freshness both before compositing and at installation.
  During a material change in mouth opening, the screen renderer can transport
  the shape paired with the installed texture for up to 45 ms. The two shapes
  must be within 100 ms of one another. Keep shape and camera capture times
  separate for reflection refreshes. The paired snapshot contains no camera buffer.
- `Virtual Makeup/LipstickTypes.swift`: product metadata, lipstick material profiles, and the
  independent wax-pencil profile and immutable sRGB liner style snapshot.
- `Virtual Makeup/LipModels.swift` and `CanonicalLipGeometry.swift`: lip/face geometry data,
  coordinate transforms, canonical topology, and mesh lookup data.
- `Virtual Makeup/LipTemporalStability.swift`: frame-rate-independent lip filter response,
  spatial and temporal motion confidence for each lip section, bounded point corrections,
  reacquisition consensus, rigid display lead, camera-plane inverse projection math, and
  capture-timestamp pacing for landmark submission. It also composes the oriented
  source-image-to-viewport mapping used by camera-driven lip reflections.
  The idle filter damps small rigid translations and neighbouring residuals
  within each arc. Confirmed expression motion removes the point dead zone.
  Limit unsupported point corrections to one 30 Hz step per observation.
  Coherent and confirmed motion retains the actual elapsed time.
- `Virtual Makeup/LipEdgeRefinement.swift`: a bounded search for luminance
  and chroma gradients in the oriented MediaPipe BGRA input. Neighbour-supported
  offsets refine screen-space smoothing targets only. Keep the unmodified
  observations for motion assessment, reliability checks and reacquisition.
- `Virtual Makeup/LipDiagnostics.swift`: throttled debug output and Release-available
  performance logging for power/thermal state, frame rates, and contour health.
  Five-second summaries include capture, delivery, render and result gaps,
  frame ages, main and ARSession queue waits, and texture outcomes.
  It also samples the camera-derived lip reflection at most 10 times per second
  and prints a one-second summary of bright-region movement in ordinary builds.
- `Virtual Makeup/LipInnerBoundary.swift`: shared inner lip coverage and recessed-colour
  profile, including a full closed-mouth fill, the open-mouth cutout, and
  hysteretic ARKit mouth-closure classification. Five central inner pairs
  supply a trimmed gap measurement. Apply the smoothed visibility curve once.
  A flat, closed seam is valid when the surrounding surface passes topology checks.
  The tooth guard requires a bright cluster inside the aperture. Camera relief
  and fixed UV grain modulate pigment transfer independently of reflection coverage.
- `Virtual Makeup/LipTextureMath.swift`: liner pressure, asymmetric feathering and
  wax transfer, plus deterministic UV noise shared with the CPU shimmer layer.
- `Virtual Makeup/LipShimmer.swift`: signed face-local camera angles, bounded
  capture-time phase and CPU reference for the Metal shimmer coat.
- `Virtual Makeup/LipMeshRenderer.swift`, `LipTextureRenderer.swift`, and
  `MetalLipColorCompositor.swift`: SceneKit geometry, camera-aware lipstick and liner colour,
  and the independent soft lip liner mask. Both colour layers sample the same captured camera
  frame and canonical UV map; liner pigment stays separate from lipstick finish and opacity.
  The screen-space mesh keeps the tracked outer contour as an exact UV/screen vertex ring
  and adds a separate outer carrier ring for feather coverage. The liner uses one closed
  reference based on the tracked outer UV landmarks. Its lower samples shift
  slightly outward and taper back to the original corners. Peak coverage sits
  inside the tracked edge on both lips. Pressure increases at Cupid's bow
  and softens at the lower centre, where the inward fade widens. Both arcs
  fade at the corners. The cached alpha mask includes subtle wax grain fixed
  in canonical UV space across texture resolutions.
  Material opacity controls pigment density
  separately from the mask shape. Metal and CPU liner colour set pigment value
  from absolute camera pixel brightness before applying local light and shadow detail.
  All finishes combine pigment coverage and reflection coverage as separate
  layers in linear RGB before the shared contour and mouth mask; the CPU camera
  fallback uses the same alpha composition. Pigment density scales only the
  pigment layer. Gloss retains its lower-lip reflection gate, with white
  reflection coverage independent of pigment density. SceneKit intensity scales
  the result.
  Shimmer overlays the wet finish with a faint pearl coat, fine platelets
  and sparse larger glints. Positions and orientations stay fixed in canonical
  UV space. Signed view angles drive the colour band and facet alignment.
  Independent smooth pulses use integer cycles per 120 seconds of AR capture
  time. The current-shine RG16Float target stores raw reflection in red and
  camera illumination before tinting in green. Only red enters shine history.
  Both compositors filter subpixel facets and apply
  `LipMaterialProfile.shimmerIntensity` independently of pigment density.
  The Metal compositor applies one analytic outer alpha
  curve, then a bounded outer-only blur that cannot raise its coverage or refill the mouth.
  Shimmer particles use a separate inner-mouth gate: when the mouth opens, their
  reflection fades out several texture pixels before the inner lip boundary.
  The lipstick's shared soft inner alpha remains unchanged.
  Gloss extracts the current camera reflection from four source-image samples
  in linear RGB, then uses a lower-lip annulus gate. Oil and satin use four guarded
  samples. All camera-derived highlights use stabilized shine history: small
  fluctuations in either direction receive a slower response while lip motion
  is low; larger changes and moving contours remain responsive. Gloss keeps
  a fast rise for newly captured reflections. A one-pixel cross filter and
  symmetric slow response stabilize only low-strength highlight edges. Weak
  fringe pixels also carry temporal confidence: while lip motion is low, new
  pixels need repeated evidence even when bright, and existing ones fade after
  repeated signal loss. Metal shine history stores the stabilized ungated mask
  and confidence in two half-float channels so the contour gate is applied once per frame;
  the CPU fallback keeps the same confidence separate from its shine history.
  Their finish thresholds, concentration, gain, and cap come from
  `LipMaterialProfile`; satin also retains bright colour detail from the captured lip texture
  while gloss and oil require a more neutral residual. No normal lobe or fixed UV highlight is
  added. The source-image mapping
  includes frame orientation, crop, and mirror. Satin keeps a soft value shoulder on pale
  pigment and converts the same camera light to more visible reflection coverage as the shade
  approaches white. The strongest camera-derived satin reflections add a narrow white core
  over the softer product-coloured sheen on both Metal and CPU paths. Other finishes and liner retain their
  established sample mapping and finish response.
- `Virtual Makeup/BlushTypes.swift` and `BlushRenderer.swift`: blush shades, three
  coverage levels, matte and radiant finishes, and a soft AR face-surface layer
  over the upper cheekbones rising toward the temples. The blush material uses
  SceneKit multiply blending with a near-white pigment tint, so captured skin
  texture, light, and shadow remain visible. Its contour samples are cached;
  product density and user opacity are baked into the tint texture on style changes.
  The radiant finish samples the captured camera luma at projected cheek vertices,
  tracks the strongest local bright cluster on each cheek, and renders a small
  moving white core with a soft surrounding halo over the pigment. The shine
  fades at the edges and is nearly invisible when the face points straight at the camera;
  cheek rotation restores its full response. The
  coordinator paces that work to at most 10 Hz on a separate queue, skips busy frames, and
  installs only a fresh result for the current face anchor. Blush style changes
  pass through the coordinator's renderer-state lock; the face occluder masks
  both cheek layers in profile.
- `Virtual Makeup/VirtualMakeup-Bridging-Header.h`: Objective-C bridging header configured in
  the Xcode project.
- `Virtual-Makeup-Info.plist`: app Info.plist, including camera permission text.
- `Podfile` and `Podfile.lock`: CocoaPods dependency definition and lockfile.
- `Virtual Makeup.xcworkspace`: preferred Xcode entry point when CocoaPods are installed.
- `Virtual Makeup.xcodeproj`: app project settings and target configuration.
- `ml-training/README.md`: lip-only model contract and training workflow.
- `ml-training/COMMERCIAL_DATA_POLICY.md`: required provenance rules for training data and weights.

Do not manually edit generated CocoaPods files under `Pods/`. Change `Podfile`, then run
`pod install` and keep generated project files consistent with the repository's chosen
dependency policy.

## Build and verification

Prefer opening/building the workspace, not the project, after Pods are installed:

```sh
open "Virtual Makeup.xcworkspace"
```

For command-line verification, use the workspace and the `Virtual Makeup` scheme when available:

```sh
xcodebuild -workspace "Virtual Makeup.xcworkspace" -scheme "Virtual Makeup" -destination 'generic/platform=iOS' build
```

This app depends on camera and AR face tracking behavior. Simulator builds can catch compile
errors, but meaningful validation requires a real device that supports `ARFaceTrackingConfiguration`.

There is currently no dedicated test target. When extracting pure logic from the tracking,
geometry, or rendering units, add focused tests for deterministic geometry, color, smoothing,
and texture math.

For the inner lip coverage and colour profile, run the standalone check from the repository root:

```sh
xcrun swiftc -module-cache-path /tmp/virtual-makeup-swift-cache "Virtual Makeup/LipInnerBoundary.swift" scripts/check_lip_inner_boundary.swift -o /tmp/virtual-makeup-inner-boundary-check
/tmp/virtual-makeup-inner-boundary-check
```

It checks paired openings, the bounded shape hold, coverage, tooth rejection and
pigment transfer. With a Metal GPU it also builds both material pipelines and
compares the CPU and shader functions across texture scales.

For local camera edge refinement with synthetic BGRA images, run

```sh
xcrun swiftc -module-cache-path /tmp/virtual-makeup-swift-cache "Virtual Makeup/LipTemporalStability.swift" "Virtual Makeup/LipEdgeRefinement.swift" scripts/check_lip_edge_refinement.swift -o /tmp/virtual-makeup-edge-check
/tmp/virtual-makeup-edge-check
```

For shimmer timing, directional response, aperture gating and CPU/Metal parity
across the four texture sizes, run

```sh
xcrun swiftc -O -module-cache-path /tmp/virtual-makeup-swift-cache "Virtual Makeup/LipTextureMath.swift" "Virtual Makeup/LipShimmer.swift" scripts/check_lip_shimmer.swift -o /tmp/virtual-makeup-shimmer-check
/tmp/virtual-makeup-shimmer-check
```

For liner pressure, feathering, corner and mouth fades, and UV-stable wax grain:

```sh
xcrun swiftc -module-cache-path /tmp/virtual-makeup-swift-cache "Virtual Makeup/LipTextureMath.swift" scripts/check_lip_liner.swift -o /tmp/virtual-makeup-liner-check
/tmp/virtual-makeup-liner-check
```

For temporal stability and source-frame projection math:

```sh
xcrun swiftc -module-cache-path /tmp/virtual-makeup-swift-cache "Virtual Makeup/LipTemporalStability.swift" scripts/check_lip_temporal_stability.swift -o /tmp/virtual-makeup-temporal-check
/tmp/virtual-makeup-temporal-check
```

This deterministic check compares the old and current rigid lead, verifies matching
activity and filter response at 15/30/60 Hz, and measures synthetic yaw/pitch parallax.
It also compares the previous global contour filter with the current point filter on seeded
noise, 3-6 pixel spikes, mouth opening, smile, and recovery after a pause. The scenarios,
measurements, and parameter rationale are in `scripts/lip_temporal_stability_validation.md`.
It checks contour response down to 10 Hz and landmark pacing under fair,
serious and critical thermal conditions against a simulated 30 FPS camera,
plus source-image mapping through rotation, mirroring, crop, and neighbor offsets.
Real camera alignment and display-image latency still require on-device capture.

For the lip-only CoreML training utilities:

```sh
python3 -m compileall ml-training
python3 ml-training/scripts/smoke_test.py
```

## Architecture guidelines

- Keep SwiftUI state and user controls in SwiftUI views. Keep camera/session/rendering code behind
  the `UIViewRepresentable` bridge.
- Treat `Coordinator` as the boundary for ARKit, MediaPipe delegate callbacks, and rendering state.
  Avoid pushing UI-only concerns into it.
- In the screen-space lip path, retain the MediaPipe contour with the ARKit pose
  from its source frame. Move it with the current rendered face pose and the
  same transport for reliability checks, smoothing, and display. At yaw/pitch,
  use per-point source-frame ARKit face depth with exact source reprojection;
  fall back to the fixed face-local screen basis or bounded similarity transform
  if depth is unavailable. The MediaPipe facial matrix belongs to its captured
  frame and is only required for the face-surface path.
- Derive adaptive smoothing activity from successive accepted raw MediaPipe
  contours after rigid transport. Keep the per-observation noise floor before
  converting residual displacement to a rate; apply elapsed-time response to
  confidence and alpha as well.
- Evaluate neighbouring motion separately on the upper and lower lip sections. A fast point
  response requires spatial support plus a following observation or corresponding ARKit
  expression evidence; ARKit does not supply the MediaPipe lip shape. Commit motion history
  only after publication checks pass. Shape changes request a validated fast response rather
  than bypassing smoothing. Reacquisition requires a run of mutually consistent candidates
  transported into one ARKit pose. After a temporal gap, invalidate the landmark epoch and
  texture generation before reacquiring; never interpolate from the old mask to a new location.
- Keep real-time paths small and predictable. Do not block ARKit renderer callbacks, AR session
  callbacks, or MediaPipe delegate queues with heavy synchronous work.
- Preserve the existing queue/lock model unless replacing it with a clearly safer concurrency
  design. `textureQueue` owns one texture request until its GPU completion and readback finish; pending
  texture work is coalesced. Never reuse compositor targets before completion. Shared mutable render, texture, detection, and viewport state must remain synchronized.
- UI state updates from background callbacks must happen on the main thread or main actor.
- Prefer extracting cohesive private types from `FaceTrackingView.swift` over adding more unrelated
  responsibility to `Coordinator`.
- Keep model and asset names stable unless all bundle lookups and Xcode target membership are
  updated together.

## Swift coding style

- Follow idiomatic Swift with early `guard` exits, small focused helpers, value types for geometry
  data, and explicit names for coordinate spaces.
- Avoid force unwraps and force casts in production paths.
- Prefer `let` over `var` when values do not change.
- Keep comments sparse and useful. Comment non-obvious math, coordinate transforms, thread-safety
  decisions, or MediaPipe/ARKit assumptions.
- Use `#if DEBUG` for diagnostic logging. Throttle logs in frame-by-frame paths.
- Keep files ASCII unless the existing file already contains localized user-facing text.
- Keep Russian user-facing strings consistent with the current UI copy unless localization is being
  introduced deliberately.

## AR, MediaPipe, and rendering rules

- Check `ARFaceTrackingConfiguration.isSupported` before starting face tracking.
- Keep MediaPipe live stream timestamps monotonic and avoid overlapping landmark detection work.
- Pace new landmark submissions by ARFrame capture timestamps; when a detector is busy or a
  frame is rate-limited, retain only the newest pending frame.
  Hold the faster cadence for 135 ms after pose or expression movement.
  With 30 FPS input, serious thermal state targets 30 Hz during movement and
  15 Hz at rest. Critical state targets 15 Hz and 10 Hz respectively.
- Prune pending frame state so delayed MediaPipe callbacks cannot grow memory usage unbounded.
- Validate landmark counts, transforms, viewport size, lip bounds, and finite numeric values before
  rendering.
- Keep coordinate transforms explicit: captured image space, viewport space, normalized landmark
  space, UV space, AR face local space, and SceneKit space should not be mixed implicitly.
- For camera-driven gloss, oil, satin, and shimmer, transport the accepted contour into the sampled AR
  frame, keep its source-image-to-viewport transform with the texture request, and accept only
  newer capture times in the same tracking epoch. Do not derive reflection movement from UV time.
- Do not regenerate high-cost textures more often than necessary. Preserve low-latency throttling
  and superseded-request checks when changing texture rendering.
- Keep the Metal lip target compact, retain source `CVMetalTexture` objects until command-buffer
  completion, and preserve the failure-counted CPU fallback when changing the compositor.
  The compositor completes asynchronously on `textureQueue`; it must not call
  `waitUntilCompleted`. Temporal resets invalidate outstanding shine-history completions.
- Keep liner RGB in its own opaque sRGB texture and the stroke coverage in the alpha-only
  material property. Apply liner pigment density and user intensity once at the SceneKit
  material, and reject texture completions from an older liner style revision. The camera-lit
  liner pass runs in the lip command buffer only while the liner is enabled; CPU fallback uses
  the same source-frame carrier mapping and linear-RGB light/detail bounds.
- Keep the tracked outer UV landmarks as the liner reference base. Offset only
  the sampled lower segment outward, tapering to zero at both mouth corners.
  Expand SceneKit coverage with a separate carrier ring so the exterior stroke
  remains on the mesh. The DEBUG-only `LipMeshRenderer.debugLinerAlignmentEnabled`
  flag overlays the tracked upper contour in cyan and the sampled liner reference in orange.
- Keep UIKit screen/window reads in SwiftUI or the view's main-thread layout callbacks; cache
  the resulting viewport/display values for SceneKit's rendering queue.
- Update the screen-space lip mesh in SceneKit's per-frame
  `didApplyAnimationsAtTime` phase; face-anchor callbacks cache the latest tracked
  anchor and node. Compute rigid prediction only for new, timestamped ARFrame
  poses whose camera transform matches the renderer camera, and hold its lead
  across duplicate render callbacks. Hide the mesh if camera frame updates stop.
  Treat ARFrame capture timestamps separately
  from the unknown presentation timestamp of ARSCNView's camera background.
- Clear SceneKit nodes and tracking state when anchors are removed, sessions stop, tracking is lost,
  or detection becomes stale.

## Dependency and project hygiene

- Update `Podfile.lock` whenever dependency versions change.
- Keep Xcode project target membership in sync with added Swift files, models, tasks, and assets.
- Avoid committing personal Xcode state such as `xcuserdata` changes unless the repository already
  intentionally tracks that exact file and the change is required.
- Do not change signing, bundle identifier, deployment targets, or supported platforms as a side
  effect of unrelated work.
- Current project settings show an iOS deployment target of `18.0`; the `Podfile` declares
  `platform :ios, '15.0'`. If deployment support is changed, reconcile both intentionally.
- Treat `ml-training/data/` and `ml-training/artifacts/` as local-only by default. Do not commit
  face images, masks, checkpoints, or exported models until dataset rights and distribution terms
  are reviewed for the commercial product.
- Do not use CelebAMask-HQ, weights trained on CelebAMask-HQ, unknown-license datasets, or scraped
  images in production training. Every training source must pass the checked-in commercial manifest
  validation.

## Change workflow

- Read the relevant code before editing. Existing implementation details are the first source of
  truth.
- Keep changes narrowly scoped to the requested behavior.
- Preserve user changes in the working tree. Do not revert unrelated edits.
- After meaningful changes, run the most relevant build or verification command available in the
  local environment and report any limitation clearly.
- If architecture, dependencies, build commands, assets, or file ownership change, update this
  `AGENTS.md` in the same change.
