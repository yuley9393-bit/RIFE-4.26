import dataclasses
import datetime
from fractions import Fraction
import inspect
import math
import os
import time
import traceback
import vapoursynth as vs

core = vs.core
_UV_KW = {}

# === NeoRTX audit pass applied (SmearKeepDup / PanHoldTsukeLocal / StepGapAsStep: each False = original behaviour) ===
# === Quick Config (Adaptive Hybrid v16.75: v16.74 + MainDwell restored to v16.68 behaviour with NeoRIFE (removes the extra forward lookahead), startup lookahead log) ===
StaticRifeMaxH = 1080               # 1920x1080 (mod-64 pad -> 1920x1088, 2.089 MP) -> native 1080p, no downscale loss
GpuBudgetMPs = 95.0                 # 95.0 * 0.98 = 93.10 MP/s -> fits F5 pans (83.5 MP/s) + full 5s K=9 (90.2 MP/s)
Static2s = "full"                   # "full" (3 inf: 0.25,0.5,0.75) | "balanced" (2 inf) | "half" (1 inf) | "off"
Static3s = "F5"                     # "F5" (5 inf when budget permits; PlainPan3Mode="steady" holds 832p at smooth R4) | "R4" | "H2" | "off"
Static2sTRemap = None  # v16.61: timesteps fed to the static lane for the 3 interpolated slots of a 2s hold (K=3, Static2s="full", HoldModelMode="active") instead of the uniform (0.25, 0.5, 0.75). Fitted from mpv screenshots (apparent progress A->B was 0.26/0.78/0.86 at t=.25/.5/.75, i.e. two fast steps then a stall). Strictly increasing, in (0,1). None = uniform (old behaviour). Only HoldL==2 slots are affected; 3s+ holds keep their own timesteps. GhostT shows the remapped t.
TsukeMode = "F5"                    # used when TsukeParallax=False or slow-drift RunTk=0: "S4" | "F5" (5-Main F[n]->F[n+3])
PlainPan3Mode = "steady"            # "steady" (smooth constant R4 without F5<->R4 flips) | "duty" (first-pan F + 1/2 F + R) | "full" (pure F)
PanDutyLookback = "auto"            # "auto" (mpv-safe 12f cap on live streams; 360-hold on seekable files) | "short" | "long"
LimbRestrain = 0.50                 # 0.50 = golden 426 default; auto-set to 1.0 on nogate NeoRIFE static when NeoRIFEAutoUniformT=True
StaticLockMode = "both"             # "off" | "main" | "static" | "both"
AdaptiveGov = False                  # True: cadence confidence + hysteresis memory choose F5 vs R4 cleanly at cel boundary
ShotProfiles = False                 # True: classify 0=Hold/Cut, 1=Acting, 2=Pan, 3=Action1s, 4=FX
DiagHUD = False                     # False = clean anime playback (+ skips LKAverage PlaneStats); set True when inspecting/tuning
TsukeDebug = False                  # True: appends detailed detector/mask props when DiagHUD or TsukeDebug is on
DiagHUDCompact = False               # True (with DiagHUD=True, TsukeDebug=False): compact HUD (<=16 FrameProps); False = capped wide HUD
DiagHUDProfile = "bright"              # "core" (14-prop cadence/lock) | "bright" (16-prop bright-branch) | "exp" (16-prop #3 det_shift + #4 GhostGuard) | "swalk" (<=16-prop SlowPanWalk calibration) | "subtle" (14-prop hold validity + smear-test inputs: HoldValid/EndIsStep/IsStep/SmearFrame/SmearMin/SmearOut/SmearDM) | "ghost" (15-prop ghost triage)
DiagHUDMaxProps = 32                # hard cap on wide/TsukeDebug FrameProps so core.text.FrameProps never overflows text-plugin prop budget
AuditPropPassthrough = False        # offline audit helper: copies routing/audit FrameProps onto out_clip without drawing OSD text
DebugLog = False                    # set True if you want to compare startup logs against your old .vpy
LogPath = os.path.join(os.environ.get("LOCALAPPDATA", os.path.dirname(os.path.abspath(globals().get("__file__", ".")))), "rife_debug.log")

# --- Hold-Length (p, L) Timing Model & Exact Dissolve Merge ---
HoldModelMode = "active"            # FIXED (v16.71): HoldModel (p, L) is the only pick driver; shadow/off modes and the Shadow* diagnostics were removed
HoldMaxLen = 5                      # max cel hold length L (2..5) supported by +-5 frame lookahead/lookbehind
ExactDissolveMerge = True           # True: bypass RIFE + StaticLock with exact 0.5 std.Merge on linear dissolves/fades
DissolveMinDiff = 0.008             # min global diff (DDiff) so stationary holds stay in hold cadence
DissolveResPix = 0.014              # 128x72 blurred midpoint residual |n - 0.5*(n-1 + n+1)| tolerance (~3.5/255)
DissolveMaxCov = 0.04               # max fraction of 128x72 pixels exceeding DissolveResPix
DissolveMeanRatio = 0.30            # max DMAverage / max(DDiff, 0.004) ratio
DissolveMaxPeak = 0.055             # max DMMax peak residual (rejects pans with edges and cel-step fades)

# --- Hybrid Model & NeoRIFE Discipline ---
ModelID = 426                       # RIFE 4.26 (occlusion-gated -> cleanly separates moving limbs across detailed static faces)
FallbackModelID = 4251
UseNeoRIFE = False                  # False = occlusion-gated linear-t RIFEMerge(426) on both lanes
NeoRIFELanes = "static"               # "static" | "main" | "both" | "off" (used only when UseNeoRIFE=True). v16.70 default "both": one NeoRIFE model family on both lanes, no second RIFE(426) engine in VRAM; InkKeep covers both lanes, LocLimbMain auto-skips
NeoRIFEPath = os.path.join("vs-plugins", "models", "55ai", "rife_v4.26.onnx")
NeoRIFEInvertT = False              # flips NeoRIFE mask only (post-limb-restraint); RIFEMerge fallback is uninverted
NeoRIFEAutoUniformT = True          # True: forces uniform t (1.0) on nogate NeoRIFE static lane to prevent double-layered limbs

# --- Adaptive Governor, Detail Rescue & Guard Knobs ---
DetailRescue = True                 # 256x144 unblurred high-contrast peak check rescues distant wide-shot blinks & lip flaps
DetailRawThresh = 0.045             # 256x144 raw peak diff (~11.5/255) to catch small facial acting
DetailBlurFloor = 0.0045            # 128x72 unblurred RMax floor to reject single-pixel mosquito noise

LockDissolveBypass = True           # True: unlocks StaticLock on strict cross-dissolves without touching pan/Tsuke cadence
LockDissolveDiff = 0.015            # minimum global diff (DDiff) for lock-only dissolve bypass
LockDissolveRatio = 0.85            # minimum |LShift| / DDiff ratio for lock-only dissolve bypass

FadeGuard = False                   # False prevents brightness-shifting pans from dropping pan cadence (True enables IsFade guard)
FlashCopy = False                   # False prevents white anime impacts/effects from stuttering with 24fps source copies
BlurSpikeMinCov = 0.0               # 0.0 keeps subtle 1.0x-1.5x localized acting active (0.002+ suppresses weak acting into dup holds)
SubIgnoreBottomPct = 0.0            # 0.0 = full frame; set 0.06 only if hardsubbed karaoke/captions cause false triggers

# --- Letterbox/Pillarbox Crop + Pop-Frame Copy (disabled by default) ---
# Baked-in bars (source pixels, EVEN numbers). Detector, both RIFE lanes and the ink lock run on the ACTIVE area only;
# the original bars are pasted back from the source at the very end (bar contents, e.g. hardsubs in a bar, stay 24fps copies).
# Measure with: ffmpeg -i file -vf cropdetect -t 60 -f null -   (crop=w:h:x:y -> L=x, T=y, R=W-w-x, B=H-h-y; round bars INWARD to even)
CropL = 0
CropT = 0
CropR = 0
CropB = 0
CropStaticMaxW = 1920               # width cap for static lane while Crop* is active (0 = height cap only)
PopFrameCopy = False                # False by default; if True, copies isolated non-shake A->B->A 1-frame pops cleanly without pre-ghost
PopMinBMax = 0.030                  # on the 128x72 blurred grid (StaticThresh is 0.0075): the pop must be a real drawing change
PopReturnRatio = 0.35               # |n-1 vs n+1| must be <= this * min(|n-1 vs n|, |n vs n+1|)

# --- Shot-Adaptive Noise/Boil Floor, Studio-Even Detection & True A->S->B Smear Guard ---
AdaptiveNoiseFloor = True           # True: raises dup/static floor on noisy/grainy encodes while preserving clean masters & slow 1s pans
NoiseFloorMaxB = 0.018              # max 128x72 blurred adaptive noise floor
NoiseFloorMaxR = 0.036              # max 128x72 unblurred adaptive noise floor
LockBoilBypass = True               # True: unlocks StaticLock on shots with active grain/line-boil (>= BoilLockThresh)
BoilLockThresh = 0.0055             # 128x72 blurred floor above which held frames carry active boil/grain
CleanSnrAdaptive = True             # True: lets verified clean masters lower static floor down to CleanStaticThresh via SNR
CleanStaticThresh = 0.0038          # min blurred static floor on clean masters when quiet hold baseline is observed (NoiseFloorB > 0)
CleanSnrMult = 3.5                  # SNR multiplier on low NoiseFloorB before clamping into [CleanStaticThresh, StaticThresh]
DarkNormAdaptive = True             # True: bounded dark-scene gain on LAvgPair so night/dim shots match daylight sensitivity
DarkNormRefLuma = 0.28              # reference mid-luma below which bounded dark gain ramps up
DarkNormMaxGain = 1.75              # max dark sensitivity boost (attenuated automatically when noise floor is elevated)
EdgeDetailWeight = True             # True: 256x144 spatial-edge-weighted lineart diff rescues thin KyoAni lines & ignores flat grain
EdgeDetailThresh = 0.032            # 256x144 lineart-gated peak diff threshold
ChromaDetDiff = True                # True: includes 128x72 U/V diff so isoluminant colored VFX & subtle tints trigger cleanly
ChromaMotScale = 0.75               # chroma diff scale relative to luma thresholds
PanNoisePixThresh = 0.022           # adaptive PanCov pixel threshold used when NoiseFloorB >= 0.008 (stops grain/fog spoofing Pan3)

SmearCopy = True                   # False = never bypass limb transitions with 4-frame RifePick=0 source copies
SmearKeepDup = True                # AUDIT fix 1: True = SmearCopy no longer clears IsDup. A smear transition always has BMax >= SmearMinBMax so base IsDup is already 0 there; the clear only fired on IsDup set by Tsuke MixDup / SlowPanWalk, erasing their cadence state and truncating HoldP/HoldQ. RifePick=0 copies, the IsStep clear and the EndIsStep veto are unchanged. False = original.
PanHoldTsukeLocal = True           # AUDIT fix 2: True = IsPanHold uses the current-frame TsukeMix only (same locality as TsukeHold). False = original +-2 frame TsukeMix OR (bleeds pan-hold routing into neighbouring non-Tsuke frames).
DupNoiseDiscriminator = True       # AUDIT fix 4: reclassify weak "changes" as noise-duplicates when the blurred peaks of the pair, its neighbour pair and the skip pair (n,n+2) are all comparable (stationary), small, and do not accumulate. Real steps leave one neighbour quiet; real motion accumulates in the skip diff. Runs AFTER Tsuke/SlowPanWalk and never touches pairs they claimed (TsukeMix / SPWClaimed); PanCov>=PanHysteresisCov (pans) and unblurred detail/edge/chroma/bright rescues veto. False = original.
NoiseDupMax = 0.016                # ceiling (128x72 blurred peak) for the discriminator; anything above is never reclassified. Internal constants: three peaks within 0.60 of each other, skip peak <= 1.35x pair peak, skip mean <= 1.45x pair mean (floor 0.002).
StepGapAsStep = True               # AUDIT fix 3: True = one shared step definition (IsStepEff) used by R3/R2 cadence AND closes the DDiff gap (DupMaxStep..SceneChangeThresh, low PanCov, not cut/pan/smear/pop/dup) that EndIsStep already accepts. False = R3/R2 use raw IsStep (original).
SmearMinBMax = 0.070                # min(|n-1 vs n|, |n vs n+1|) 128x72 blurred peak required for smear/impact guard
SmearMinMidDev = 0.055              # min |n - 0.5*(n-1 + n+1)| peak residual (rejects dissolves & linear steps)
SmearIsoRatio = 2.0                 # bilateral spike must exceed both adjacent transitions by >= this ratio
SmearRecurVeto = True               # v16.77 opt-in: a smear candidate that ALSO fired 3 source frames earlier is a repeating cadence (phase-offset layered 3s walk), not an isolated smear -> do not copy. Past frames only (no extra lookahead), so the first occurrence in a walk is still copied once. Measured on Clannad: false positives recur every 3 frames; real smears are rare isolated events (not yet validated on real smears).
Layered3sBridge = True              # bridges staggered 3s mosaic walks (Dup, Step, Step, Dup with SmearNC<=0.006) across S0->S3
HammerSmearRescue = False           # False = prevent thin limb swings from triggering SmearCopy jumps
HammerMinHMax = 0.175               # min per-transition DarkGain-scaled HMax strength (min of outgoing/incoming) for a hammer candidate
HammerMinEMax = 0.140               # min per-transition DarkGain-scaled EMax strength (min of outgoing/incoming) for a hammer candidate
HammerIsoRatio = 2.25               # strength must exceed the larger neighbor transition (n-2->n-1, n+1->n+2) by >= this ratio
HammerMinBMax = 0.018               # min 128x72 blurred peak (also floored by 4*NoiseFloorB) so 1px compression noise never triggers SmearCopy

# --- Adaptive Hybrid v16.51 Upgrades (ON by default; independent switches) ---
DiagExport = False                  # False by default (live mpv speed); True re-exports all 29 side-clip stats onto det/meta for probe.py & HUD
# Problem 1: ExactDissolve vs panning background (+ static logo)
PanShiftProbe = True                # True: 128x72 global shift coverage-drop probe (PanShiftDrop / PanShiftCov0)
PanShiftAlways = False              # False = lazy-gated via akarin.Select (0 ms CPU on non-dissolve frames); True = evaluate every frame for HUD
PanShiftBank = "quincunx2d"         # "quincunx2d" (compact 60-cand 2D half-pel + +-4px fast axial) | "axial" (1D half-pel only)
PanShiftMax = 6                     # max dense axial half-pel displacement (-6..+6 = +-3px @128x72, plus +-4px axial in quincunx2d)
PanGuardDiag = True                 # True: exports ExactDissolveRaw, PanEvidence, ExactDissolveEff onto meta
ExactDissolvePanGuard = True        # True: ExactDissolveEff = ExactDissolveRaw * (1 - PanEvidence) drives pick 6 / hold / shadow / gov
PanEvidenceMode = "shift"           # "shift" (lazy 2D global-shift coverage drop; preserves stationary dissolves) | "panraw" (k-of-3 PanRaw) | "hybrid"
PanGuardMinPanRaw = 2               # k-of-3 neighbors (n-1, n, n+1) required for PanEvidence
PanShiftDropMin = 0.35              # min PanShiftDrop for shift-based PanEvidence
PanShiftCovMin = 0.04               # min PanShiftCov0 for shift-drop ratio to be meaningful
# Problem 2: Pan + held foreground character ink preservation (and optional ROI probe)
LockUnlockOnPan = False             # False = keep per-pixel ink lock (|A-B|<=3.5 & edge>=12) during pans (helps static char ink over panning BG); True = v16.50 full unlock on IsPanHold & PanCov>=0.5
# Problem 3: Bright low-contrast micro-motion rescue (signed 5x5 coherence + local bright ramp + bilateral AND persistence)
BrightNormAdaptive = True           # True: local 256x144 bright-region diff/edge boost (BRMax/BEMax; noise-attenuated, clip-gated)
BrightCoherentRescue = True         # True: 5x5 signed BoxBlur(2,2) bright coherent-motion branch (BC1Max; noise-floored, clip-gated)
BrightPersistGuard = True           # True: bilateral AND skip-2 persistence gate on bright rescues (kills both legs of A->A'->A shimmer)
BrightNormRefLuma = 0.75            # local bright reference luma above which bright rescue activates
BrightNormMaxGain = 1.50            # max bright-region gain for BRMax/BEMax (automatically backed off when NoiseFloorB rises)
BrightClipLevel = 0.970             # exclude clipped studio highlights max(F[n],F[n+1]) > this (set ~0.985 for full-range 0..255 sources)
BrightCohThresh = 0.014             # min 5x5 signed BoxBlur(2,2) bright shift (~3.6/255) when NoiseFloor is low
BrightPersistRatio = 0.60           # min skip-2 / step ratio required on BOTH forward and backward skips
# Experimental (#3 PanVector/Fine + #4 Collapse-to-Blend GhostGuard)
GhostProbe = False                   # True: lazy 480x270 collapse-to-blend ghost detector + runtime gate/snap
GhostProbeMain = False              # False: probe, GhostGate and GhostSnap run only on RifePick==2 (static lane). Occlusion-gated main 426 is not a collapse source, and fast 1s bursts no longer pay the CPU ghost graph beside Anime4K. True = v16.64 (also RifePick==1).
GhostMinDiff = 0.10                 # min |A - B| per-channel RGB diff to test disocclusion ghost (catches gray-on-cyan). Probe/Gate only — snap uses GhostSnapMinDiff.
GhostMinDev = 0.030                 # min min(|I - A|, |I - B|) so clean warps stay 0.0 on the PROBE. Snap uses GhostSnapMinDev.
GhostBlendRatio = 0.36              # max blend-collapse ratio vs |A - B| (1.0 plateau up to 0.16*dab). Probe/Gate score, unchanged so P0 GhostGate stays comparable.
GhostPatchMin = 0.25                # probe blob density for GhostScore / GhostGate only. Snap does not use this mask.
GhostSnapStrength = 0.0             # v16.76c: default OFF. Confirmed on a 3s hold: the snap pastes an UNWARPED keyframe over limbs that moved ~45px/step, and that paste (75% opaque, misplaced) was the visible ghost. Raw static-lane output is cleaner. 0.0 = probe-only. 0.75 still means 75% nearer keyframe, but only inside a FILLED timestep-blend core (see GhostSnapFillHold) and only on HoldL>=2 slots (v16.73). It no longer paints that keyframe over a clean limb rim.
GhostSnapFillHold = 0.35            # min 5x5 occupancy of a hard collapse core for the snap (runtime clamp is 0.35..0.92, so anything below 0.35 behaves as 0.35). v16.73: GhostSnap runs ONLY on HoldL>=2 slots (2s/3s holds with a stationary background); on continuous 1s motion it pasted an unaligned keyframe over moving texture (shimmer) and is now off there. On a hold the nearer keyframe's limb is a different drawing; only a solid crossfade may be repainted.
GhostSnapMinDiff = 0.10             # snap-only |A-B| floor (shirt-vs-bush still passes; same-surface shading does not). Does not move GhostScore.
GhostSnapMinDev = 0.05              # snap pixel must be at least this far from BOTH endpoints, so a clean warp that already landed on the sleeve is left alone
GhostSnapDevFrac = 0.45             # and >= this fraction of the blend's own gap, min(t,1-t)*|A-B|. A real t=0.20 ghost is ~1.0 of that gap; a pixel sitting on an endpoint is ~0.
GhostSnapCore = 0.70                # per-pixel collapse against (1-t)*A+t*B only. The v16.64 min(|I-blend|, |I-midpoint|) shortcut is probe-only — it was flagging 50% rims on GhostT 0.20/0.80 slots.
GhostSnapMinCov = 0.00012           # min strict-mask average (480x270) before the full-res merge is even requested. ~a filled fingertip. 0 coverage skips MaskedMerge entirely.
GhostMaxArea = 0.35                 # max PROBE GhostScore for localized patch snap (hands off to Runtime Quality Gate above GhostGateHi)
GhostSnapMaxCov = 0.38              # max [A,B] changed-frame fraction for unshifted patch snap (protects panning backgrounds)
GhostGate = True                    # True: Runtime Quality Gate with 4-slot hysteresis copies clean endpoint on severe whole-frame collapse
GhostGateHi = 0.36                  # attack threshold: GhostScore >= this (and ExactDissolve==0) switches slot to clean A/B copy
GhostGateLo = 0.20                  # hysteresis release threshold over trailing 4-slot window (stops Copy<->Morph chatter on chaotic bursts)
GhostOverlay = False                # True: tints detected ghost blobs magenta for visual inspection (v16.76: tint is now translucent, see GhostOverlayAlpha, so the snapped result stays visible under it)
GhostSnapCoreStrength = 0.75        # v16.76b: extra keyframe weight ONLY deep inside the snap core (>=2 probe cells from the mask edge); never below GhostSnapStrength. 0.75 (= GhostSnapStrength) is an exact no-op, i.e. the v16.75 weight map. Raise to ~0.85-0.9 to remove more crossfade residue; 1.0 pastes the UNWARPED keyframe at full opacity and can pop/misalign when the limb moved far.
GhostOverlayAlpha = 0.40            # v16.76: magenta opacity of the GhostOverlay tint (independent of snap weight, so the repaint underneath can be judged)
InkKeepStrength = 0.0               # thin-ink contrast conservation on the NeoRIFE static lane (v16.74: static lane only); the only InkKeep knob, 0.0 = off. 1.0 restores ~the measured loss; >1.0 overshoots thin lines and wider lines, keep <= 1.25
SlowPanWalkRescue = True            # MPV REQUIREMENT: set buffered-frames=24 (or higher) in mpv.conf - SPW -> det -> det_p4 looks ~9 source frames (~22 output frames in flight) ahead; buffered-frames=20 dropped frames, 24 verified clean. Active: slow tracking pan + small FG character on 2s/3s -> cadence override (IsDup/IsStep) from cheap 256x144 9-tap pan tracker; builds 0 nodes when False
SlowPanWalkBridge = True            # Active (needs SlowPanWalkRescue, HoldModelMode="active"): pan-aligned 2s+3s cel bridge before static-lane RIFE, shifted back by +t*(v[n]+v[n+1])
SlowPanWalkPulseRatio = 1.35        # character-step pulse: pan-compensated residual must be >= ratio x BOTH neighbouring transitions
SlowPanWalkPulseGap = 0.0008        # ...and exceed the larger neighbour by this absolute margin (excess-MAD units @256x144)
SlowPanWalkResidMax = 0.060         # ...and stay below this (larger = whole-frame action, not a walking character)
SlowPanWalkHoldMax = 0.008          # rigid-pan veto: ABSOLUTE ceiling on the held pair's pan-compensated residual (a quiet pair must be quiet, not just quieter than its flanks)
SlowPanWalkHalfPx = True            # bridge shift banks in 0.5 lane-px steps (bilinear mean on odd steps: <=0.25 px error, slightly softens those bridged frames); False = integer px (<=0.5 px error, sharp)
SlowPanWalk3s = True                # also detect 3s cel holds (pulse A, quiet Q, Q, pulse A): live HUD showed the walk is A Q Q A Q Q, i.e. period 3. False = 2s only (v16.57 behaviour)
SlowPanWalkMaxLen = 3               # v16.77: longest held-cel run the walk detector may mark (2..4). 3 = v16.75 behaviour (identical graph). 4 adds 4s holds (pulse,Q,Q,Q,pulse), widens the bridge window to +-3 and AOft+BOft<=3; costs +1 source frame of lookahead (S[n+4]) beyond 3s, so re-verify mpv buffered-frames/drops. Capped at 4 (5s needs +2 lookahead and a +-4 window). Needs HoldMaxLen>=4.
SlowPanWalkBridgeSelfTest = False      # v16.77 dev-only: True eagerly builds the post-shift bank (~72 Expr nodes) on the pre-RIFE clip at startup, as the old always-on smoke test did, and logs how long it took. False = no startup cost (normal playback). Construction-time check only: Expr JIT / backend errors still appear on the first rendered bridge frame.
SlowPanWalkResidFloor = 0.003       # per-pixel residual floor (noise) subtracted before averaging
SlowPanWalkOffMax = 1.5             # slow-pan gate: |sub-step vector| <= this many half-pel steps (1 step = 3.75 px @1080p; estimates above ~2.6 px/frame over-read, so this accepts true pans up to ~3 px/frame)
SlowPanWalkMinDiff = 0.0003         # lazy pre-gate on DDiff (v16.56: was 0.002; gate must not drop quiet pairs of a slow pan, SWG=0 on a pair vetoes any hold within +-2). Below = truly static
SlowPanWalkMaxDiff = 0.125          # v16.56: was 0.060; = DupMaxStep, i.e. the full range in which IsStep can be 1. Above = big pan / whip (existing paths)

RifeMaxH = 1080
MainLaneImpl = "merge"
StaticMaxH = 1080
StaticScale = 1.0
AlignMod64 = True
PreserveAspectInInference = True
Force8BitOutput = False
OutputDither = "auto"

BudgetHeadroom = 0.98
Budget3sGuard = True                # governor: F5 over budget -> tsuke S(4) | plain Pan3 F/R duty | non-pan R(4)
Budget2sGuard = "tsuke"             # "tsuke" | "all" | True | False
ConfF5Min = 0.45                    # AdaptiveGov: CadenceConf attack floor to run F(5) instead of R(4)
ConfF5ActingMin = 0.55              # AdaptiveGov + ShotProfiles: tighter F(5) floor when plateau line-boil > CloseupRawThresh
ConfF5ExitMin = 0.62                # Temporal Confidence Memory: hysteresis bar before recovering R(4) -> F(5)
R4Exact = False                     # False = golden uniform [0.2,0.4,0.6,0.8] R4 slots (True causes 0->0->1/3 2x speed-jump)
FXCopySig = False                   # False = never copy FX frames (prevents false 0.2s copy stalls on uneven acting steps)
Force3sGovernor = False             # False: uses natural 47.04 MP/s budget (1/2 F(5) pan duty, no PanSustainMPs choke)
PanSustainMPs = 40.0                # sustained static-lane MP/s allowed on 3s pans under forced governor
GovStdDuty = 0                      # 0 = steady uniform R(4) on 3s acting holds (prevents 1-in-3 F5<->R4 cadence flips)
MainDwell = True                    # True: isolated 1-frame main-lane picks fall to static lane (stops dual-engine hitches). Inactive when NeoRIFE is on the static lane: there UseMain1s already needs a neighbouring motion run (or IsFast), so the dwell is redundant, and its forward neighbour read (_shift_forward(meta_1x,1)) pulled the whole meta chain one more source frame ahead (v16.72-v16.74 regression: extra lookahead beyond mpv buffered-frames => periodic stall bursts)

RestrainDiv = 8
RestrainD0 = 16
RestrainD1 = 64
RestrainPanCoverage = 0.25

StaticLockTol = 3.5                 # 8-bit luma tolerance to count stationary ink between A and B
StaticLockEdge = 12.0               # 8-bit luma edge contrast threshold to target lineart
StaticLockChroma = True             # lock U/V under the same stationary-ink predicate
StaticLockStrict = True             # True: requires B-side edge + 3x3 A/B patch match + despeckle + interp-mean check (stops moving-line pins & fast texture overlaps while keeping stationary ink crisp)
MainEdgeSharpen = 0.0
StaticEdgeSharpen = 0.0

VSThreads = 8                       # 8 avoids excess threads parking on two single-stream TRT engines
VSCacheMB = 4096
UseTrtRtx = False
MainNumStreams = 1
StaticNumStreams = 1
MainCudaGraph = "auto"              # "auto" (True for mod-64 426, False for 4251/NeoRIFE main on 6 GB VRAM) | True | False
StaticCudaGraph = True
WorkspaceMB = 512
BuilderOptLevel = 4
TilingOptLevel = 0
L2LimitForTiling = -1
MaxAuxStreams = 0
UseTF32 = True
UseFP16 = True
StaticShape = True
ShortPath = True
MainResizer = "Spline36"
StaticDownResizer = "Spline36"
StaticUpResizer = "Spline36"
ChromaKernel = "catmull"

# --- Golden 128x72 Detector Thresholds (identical to v16.48.1-426) ---
StaticThresh = 0.0075
MoveThresh = 0.0075
ActiveStaticThresh = 0.0038
CloseupRawThresh = 0.0095
CloseupBlurFloor = 0.0025
Bridge4s = True
MainRunThresh = 0.052
MainMotionThresh = 0.075
DupMaxStep = 0.125
OrbitMaxStep = 0.135
PanStepMinCov = 0.14
SceneChangeThresh = 0.145
PanInertiaThresh = 0.055
HardCutThresh = 0.220
OrbitCutCeiling = 0.300
UseSCDetect = True
SCDetectThresh = 0.14
StrictCadenceOnly = True
AntiPingPong1s = True
SkipStaticRife = True
PanRouteToStatic = True
PanMinCoverage = 0.25
PanHysteresisCov = 0.18
PanPixThresh = 0.012
PanMinDiff = 0.012
CloseupCov = 0.14
CloseupDiff = 0.015
OrbitStepCadence = True
TsukePanCadence = True
TsukePulseRatio = 1.30
TsukePulseGap = 0.004
TsukeBaseMin = 0.0028
TsukeSteady = 0.50
TsukeParallax = True                # True = adjacent F[n]->F[n+1] @ 0.5 via Main 426 on all RunTk odd slots (smooth 48fps BG, zero 3f smear/budget drop); False = TsukeMode (S4/F5)

EngineCacheDir = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.dirname(os.path.abspath(globals().get("__file__", ".")))),
    "vsmlrt_trt_cache",
)


def _log(msg: str):
    if not DebugLog:
        return
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    try:
        with open(LogPath, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {msg}\n")
    except Exception:
        pass


def _init_log():
    if not DebugLog:
        return
    try:
        _log_dir = os.path.dirname(LogPath)
        if _log_dir:
            os.makedirs(_log_dir, exist_ok=True)
        with open(LogPath, "w", encoding="utf-8") as f:
            now = datetime.datetime.now()
            f.write(f"RIFE DEBUG LOG v16.77-AdaptiveHybrid (FillCoreSnap + StaticGhostProbe + Steady Pan3 + SlowPanWalk)  {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"[{now.strftime('%H:%M:%S')}] script file: {globals().get('__file__')}\n")
            f.write(f"[{now.strftime('%H:%M:%S')}] {core.version()}\n")
    except Exception:
        pass


def _accepted_keys(fn):
    keys = set()
    try:
        if dataclasses.is_dataclass(fn):
            keys.update(f.name for f in dataclasses.fields(fn))
        else:
            for name, param in inspect.signature(fn).parameters.items():
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    return None
                elif param.kind != inspect.Parameter.VAR_POSITIONAL:
                    keys.add(name)
    except (TypeError, ValueError):
        return None
    return keys or None


def _filter_kwargs(fn, kwargs: dict) -> dict:
    allowed = _accepted_keys(fn)
    if allowed is None:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in allowed}


def _call_filtered(fn, *args, **kwargs):
    return fn(*args, **_filter_kwargs(fn, kwargs))


def _resolve_onnx_path(rel_or_abs: str):
    rel_norm = os.path.normpath(os.path.expanduser(rel_or_abs))
    if os.path.isfile(rel_norm):
        return os.path.abspath(rel_norm)

    here = os.path.dirname(os.path.abspath(globals().get("__file__", ".")))
    base = os.path.basename(rel_norm)
    common_dirs = (
        "",
        "models",
        "vs-plugins",
        os.path.join("vs-plugins", "models"),
        os.path.join("vs-plugins", "models", "55ai"),
        os.path.join("plugins", "models"),
        os.path.join("vapoursynth64", "plugins", "models"),
    )

    roots = []
    cur = here
    for _ in range(8):
        roots.append(cur)
        for sub in common_dirs:
            for tail in (rel_norm, base):
                cand = os.path.join(cur, sub, tail) if sub else os.path.join(cur, tail)
                if os.path.isfile(cand):
                    return os.path.abspath(cand)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    # Bounded recursive scan under script folder (and parent) for exact filename or NeoRIFE*.onnx
    scan_bases = [here] + ([os.path.dirname(here)] if os.path.dirname(here) != here else [])
    fallback_hits = []
    is_neo = "neorife" in base.lower()
    for root_dir in scan_bases:
        base_depth = root_dir.rstrip(os.sep).count(os.sep)
        for cur_dir, dirs, files in os.walk(root_dir):
            if cur_dir.rstrip(os.sep).count(os.sep) - base_depth >= 5:
                dirs[:] = []
                continue
            for fn in files:
                if not fn.lower().endswith(".onnx"):
                    continue
                if fn.lower() == base.lower():
                    return os.path.abspath(os.path.join(cur_dir, fn))
                if is_neo and "neorife" in fn.lower():
                    fallback_hits.append(os.path.abspath(os.path.join(cur_dir, fn)))

    if fallback_hits:
        fallback_hits.sort(key=lambda p: ("fp16" not in p.lower(), "nogate" not in p.lower(), len(p)))
        return fallback_hits[0]
    return None

def _scaled_dims(w: int, h: int, max_h: int, align64: bool, max_w: int = 0):
    fits_h = (max_h <= 0 or h <= max_h)
    fits_w = (max_w <= 0 or w <= max_w)
    if fits_h and fits_w:
        return (w - (w % 2), h - (h % 2))
    s_h = float(max_h) / h if not fits_h else 1.0
    s_w = float(max_w) / w if not fits_w else 1.0
    if s_h <= s_w:
        th = float(max_h)
        tw = w * th / h
    else:
        tw = float(max_w)
        th = h * tw / w
    if align64:
        return (max(64, int(round(tw / 64.0)) * 64), max(64, int(round(th / 64.0)) * 64))
    return (max(64, int(round(tw / 2.0)) * 2), max(64, int(round(th / 2.0)) * 2))


def _padded_mp(wh, align: int = 64):
    pw = -(-wh[0] // align) * align
    ph = -(-wh[1] // align) * align
    return pw * ph / 1e6


def _fit_dims_even(src_w: int, src_h: int, canvas_w: int, canvas_h: int, preserve: bool = True):
    if not preserve:
        return (canvas_w - (canvas_w % 2), canvas_h - (canvas_h % 2))
    if min(src_w, src_h, canvas_w, canvas_h) <= 0:
        raise ValueError("Aspect-fit dimensions must be positive")
    scale = min(canvas_w / float(src_w), canvas_h / float(src_h))
    fit_w = max(2, min(canvas_w - (canvas_w % 2), int(round(src_w * scale / 2.0)) * 2))
    fit_h = max(2, min(canvas_h - (canvas_h % 2), int(round(src_h * scale / 2.0)) * 2))
    return (fit_w, fit_h)


def _canvas_borders(fit_wh, canvas_wh):
    dw = canvas_wh[0] - fit_wh[0]
    dh = canvas_wh[1] - fit_wh[1]
    if dw < 0 or dh < 0:
        raise ValueError(f"Content {fit_wh} exceeds inference canvas {canvas_wh}")
    left = dw // 2
    top = dh // 2
    return (left, top, dw - left, dh - top)


def _pad_to_canvas(clip, canvas_w: int, canvas_h: int, borders):
    left, top, right, bottom = borders
    if not any(borders):
        return clip
    if clip.width + left + right != canvas_w or clip.height + top + bottom != canvas_h:
        raise ValueError("Padding geometry does not match requested inference canvas")
    return core.resize.Point(
        clip,
        width=canvas_w,
        height=canvas_h,
        src_left=-left,
        src_top=-top,
        src_width=canvas_w,
        src_height=canvas_h,
    )


def _crop_borders(clip, borders):
    left, top, right, bottom = borders
    if not any(borders):
        return clip
    return core.std.Crop(clip, left=left, top=top, right=right, bottom=bottom)


def _pad_mod(clip, pad_w: int, pad_h: int):
    if pad_w == 0 and pad_h == 0:
        return clip
    pw = clip.width + pad_w
    ph = clip.height + pad_h
    return core.resize.Point(
        clip, width=pw, height=ph, src_left=0, src_top=0, src_width=pw, src_height=ph
    )


def _crop_mod(clip, pad_w: int, pad_h: int):
    if pad_w == 0 and pad_h == 0:
        return clip
    return core.std.Crop(clip, right=pad_w, bottom=pad_h)


def _resize_clip(clip, width, height, fmt, resizer, matrix_in_s=None, matrix_s=None, dither_type=None):
    kwargs = {"width": width, "height": height, "format": fmt}
    if matrix_in_s is not None:
        kwargs["matrix_in_s"] = matrix_in_s
    if matrix_s is not None:
        kwargs["matrix_s"] = matrix_s
    if dither_type is not None:
        kwargs["dither_type"] = dither_type
    kwargs.update(_UV_KW)
    if clip.width == width and clip.height == height:
        return core.resize.Bilinear(clip, **kwargs)
    if resizer == "Bilinear":
        return core.resize.Bilinear(clip, **kwargs)
    if resizer == "Lanczos":
        return core.resize.Lanczos(clip, filter_param_a=3, **kwargs)
    if resizer == "CatmullRom":
        return core.resize.Bicubic(clip, filter_param_a=0.0, filter_param_b=0.5, **kwargs)
    if resizer == "Bicubic":
        return core.resize.Bicubic(clip, **kwargs)
    return core.resize.Spline36(clip, **kwargs)


def _apply_luma_recovery(clip, strength: float):
    if strength <= 0.0:
        return clip
    expr_y = (
        f"x[0,-1] n! x[0,1] s! x[-1,0] w! x[1,0] e! "
        f"x n@ min s@ min w@ min e@ min lo! "
        f"x n@ max s@ max w@ max e@ max hi! "
        f"x dup n@ s@ + w@ + e@ + 0.25 * - {strength:.4f} * + "
        f"lo@ max hi@ min"
    )
    return core.akarin.Expr(clips=[clip], expr=[expr_y, "", ""])


def _shift_forward(clip, n: int):
    length = clip.num_frames
    if n <= 0 or length <= 1:
        return clip
    if n >= length:
        return clip[-1] * length
    return clip[n:] + clip[-1] * n


def _shift_backward(clip, n: int):
    length = clip.num_frames
    if n <= 0 or length <= 1:
        return clip
    if n >= length:
        return clip[0] * length
    return clip[0] * n + clip[:-n]


def _audit_config(
    raw_use_neo, neo_lanes, neo_onnx, has_vs_inf, use_neo_any, use_neo_main, use_neo_static, neo_invert_t,
    model_id, stat_wh, stat_align, gov3_on, mode2, mode3,
    plain_pan3_mode, budget_2s_guard, tsuke_on, raw_limb_restrain, eff_limb_restrain, neo_auto_uniform,
    bridge_4s, strict_cadence, skip_static_rife, anti_pingpong_1s,
    pan_route_static, main_cuda_graph, static_cuda_graph,
    static_lock_mode, blur_min_cov, diag_hud, adaptive_gov, shot_profiles,
    hold_mode="shadow", hold_max_len=5, hold_k_map=None, exact_dissolve=True,
    force_gov3=False, duty_3s=0, pan_cap=0.0, std_duty=0, main_dwell=False, raw_main_dwell=False, hammer_smear=False,
    adaptive_noise=True, lock_boil_bypass=True, smear_copy=True,
    clean_snr=True, dark_norm=True, edge_detail=True, chroma_diff=True,
    pan_guard=False, pan_evidence_mode="shift", pan_shift_probe=False,
    lock_unlock_on_pan=True, bright_norm=False, bright_coh=False, bright_persist=False, diag_export=False,
):
    notes = []
    if raw_use_neo and neo_lanes == "off":
        notes.append("CONFLICT: UseNeoRIFE=True ignored because NeoRIFELanes='off'.")
    elif raw_use_neo and not has_vs_inf:
        notes.append("CONFLICT: UseNeoRIFE=True disabled because vsmlrt.inference is missing.")
    elif raw_use_neo and not neo_onnx:
        notes.append(f"FALLBACK: NeoRIFE ONNX not found; static lane switches to RIFEMerge({model_id}) padded mod-{stat_align}.")
    if neo_invert_t and not use_neo_any:
        notes.append("REDUNDANT: NeoRIFEInvertT=True has no effect when NeoRIFE is inactive (RIFEMerge ignores invert_t).")
    if use_neo_static and (mode2 != "off" or mode3 != "off"):
        notes.append("GHOST_RISK: NeoRIFE_nogate lacks occlusion gating and can double-layer subtle hand/limb motion; UseNeoRIFE=False uses RIFEMerge(426).")
        if neo_auto_uniform and raw_limb_restrain < 1.0:
            notes.append(f"NEO_DISCIPLINE: NeoRIFEAutoUniformT=True forced static LimbRestrain {raw_limb_restrain:.2f} -> 1.0 (uniform t) for nogate NeoRIFE.")
        elif eff_limb_restrain < 1.0:
            notes.append("GHOST_RISK: LimbRestrain < 1.0 with NeoRIFE_nogate feeds non-uniform t(x,y) and can split/ghost limbs; enable NeoRIFEAutoUniformT=True or set LimbRestrain=1.0.")
    if gov3_on and mode3 == "F5":
        _pan_gov_label = f"F-duty 1/{duty_3s}" if (plain_pan3_mode == "duty" and duty_3s > 0) else f"{plain_pan3_mode} R(4)" if plain_pan3_mode == "steady" else f"{plain_pan3_mode} F(5)"
        notes.append(
            f"GOV3: active (forced={force_gov3}) pan cap={pan_cap:.2f} inf/draw @ {stat_wh[0]}x{stat_wh[1]} (mod{stat_align}); "
            f"pans={_pan_gov_label}, "
            f"std holds F5 1/{std_duty if (shot_profiles and std_duty > 0) else 'off'}, rest R(4)."
        )
    if mode3 != "F5" and plain_pan3_mode != "steady":
        notes.append(f"REDUNDANT: PlainPan3Mode={plain_pan3_mode!r} only triggers when Static3s='F5' and 3s governor intervenes.")
    if not tsuke_on and budget_2s_guard == "tsuke":
        notes.append("DORMANT: Budget2sGuard='tsuke' has no target while TsukePanCadence=False.")
    if eff_limb_restrain < 1.0 and mode2 == "off" and mode3 == "off":
        notes.append("REDUNDANT: LimbRestrain < 1.0 is inactive when Static2s='off' and Static3s='off'.")
    if bridge_4s and not strict_cadence:
        notes.append("DISABLED: Bridge4s=True is gated off while StrictCadenceOnly=False.")
    if not skip_static_rife and anti_pingpong_1s:
        notes.append("INTERACTION: SkipStaticRife=False pushes static holds through static RIFE even when UseMain1s=0.")
    if pan_route_static and mode2 == "off" and mode3 == "off":
        notes.append("CONFLICT: PanRouteToStatic=True cannot route pans to static because Static2s and Static3s are 'off'.")
    if main_cuda_graph and (model_id == 4251 or use_neo_main):
        notes.append("VRAM_RISK: MainCudaGraph=True with 4251/NeoRIFE main can exhaust 6 GB VRAM graph pool at 1080p alongside static graphs.")
    if not static_cuda_graph:
        notes.append("PERF_NOTE: StaticCudaGraph=False adds kernel launch overhead on frequent 2s/3s static evaluations.")
    if blur_min_cov > 0.0:
        notes.append(f"ACTING_RISK: BlurSpikeMinCov={blur_min_cov:.4f} can suppress subtle 1.0x-1.5x limb acting into dup holds.")
    if static_lock_mode == "off" and diag_hud:
        notes.append("DIAG_NOTE: StaticLockMode='off' -> HUD LKAverage will stay at 0.0%.")
    if not adaptive_gov:
        notes.append("MODE_NOTE: AdaptiveGov=False -> fixed threshold cadence selection only.")
    if not shot_profiles:
        notes.append("MODE_NOTE: ShotProfiles=False -> shot personality classifier bypassed.")
    if hold_mode != "off":
        _k_str = ", ".join(f"{L}s:{k}" for L, k in sorted((hold_k_map or {}).items()) if L >= 2)
        notes.append(f"HOLD_MODEL: mode={hold_mode} maxL={hold_max_len} budgetK=({_k_str}).")
    if exact_dissolve:
        notes.append("EXACT_DISSOLVE: active (0.5 std.Merge replaces main/static RIFE & StaticLock on dual-verified linear dissolves/fades).")
        if pan_guard:
            notes.append(f"EXACT_DISSOLVE_PAN_GUARD: active (mode={pan_evidence_mode}, k={PanGuardMinPanRaw}, shiftProbe={pan_shift_probe}, bank={PanShiftBank}).")
    elif pan_guard:
        notes.append("DORMANT: ExactDissolvePanGuard=True has no target while ExactDissolveMerge=False.")
    if force_gov3 and not gov3_on:
        notes.append("DORMANT: Force3sGovernor=True inactive (needs Budget3sGuard=True, an F5 cadence, and PanSustainMPs < F(5) cost).")
    if gov3_on and plain_pan3_mode == "duty" and duty_3s <= 0:
        notes.append("OVERRIDE: PlainPan3Mode='duty' degraded to steady R(4) (PanSustainMPs leaves <= 4 inf/draw).")
    if gov3_on and std_duty > 0 and not shot_profiles:
        notes.append("DORMANT: GovStdDuty needs ShotProfiles=True (ShotID 1) -> std holds stay R(4) under the governor.")
    if main_dwell:
        notes.append("MAIN_DWELL: active (isolated 1-frame main-lane picks drop to static unless neighbored or IsFast=1).")
    elif raw_main_dwell and use_neo_static:
        notes.append("MAIN_DWELL: bypassed while NeoRIFE static is active (prevents dropping isolated 1s acting onto nogate NeoRIFE).")
    if lock_boil_bypass and not adaptive_noise:
        notes.append("DORMANT: LockBoilBypass=True requires AdaptiveNoiseFloor=True.")
    elif lock_boil_bypass and static_lock_mode == "off":
        notes.append("DORMANT: LockBoilBypass=True inactive while StaticLockMode='off'.")
    if clean_snr and not adaptive_noise:
        notes.append("DORMANT: CleanSnrAdaptive=True requires AdaptiveNoiseFloor=True.")
    if not smear_copy:
        notes.append("MODE_NOTE: SmearCopy=False -> isolated A->S->B smears & sub-cut impact frames interpolate on RIFE.")
    elif hammer_smear:
        notes.append(f"HAMMER_SMEAR: active (256x144 thin-smear rescue: minH={HammerMinHMax:.3f}, minE={HammerMinEMax:.3f}, iso={HammerIsoRatio:.2f}x, minB={HammerMinBMax:.3f}).")
    if dark_norm or edge_detail or chroma_diff:
        notes.append(f"STUDIO_EVEN: darkNorm={dark_norm} edgeDetail256={edge_detail} chromaUV={chroma_diff}.")
    if not lock_unlock_on_pan and static_lock_mode != "off":
        notes.append("PAN_INK_LOCK: LockUnlockOnPan=False keeps StaticLock active during strong pans (held foreground ink protection).")
    if bright_norm or bright_coh:
        notes.append(f"BRIGHT_RESCUE: norm={bright_norm}(ref={BrightNormRefLuma:.2f},gain={BrightNormMaxGain:.2f}) coherent5x5={bright_coh}(th={BrightCohThresh:.3f}) persistAND={bright_persist}@{BrightPersistRatio:.2f} clip<={BrightClipLevel:.3f}.")
    elif bright_persist:
        notes.append("DORMANT: BrightPersistGuard=True inactive while BrightNormAdaptive=False and BrightCoherentRescue=False.")
    if diag_export:
        notes.append("DIAG_EXPORT: side-clip properties re-exported onto det/meta.")
    return notes


core.num_threads = VSThreads
core.max_cache_size = VSCacheMB
_init_log()

try:
    import vsmlrt

    os.makedirs(EngineCacheDir, exist_ok=True)

    if ChromaKernel == "catmull":
        try:
            _probe = core.std.BlankClip(width=64, height=64, format=vs.YUV420P8, length=1)
            _uv = dict(resample_filter_uv="bicubic", filter_param_a_uv=0.0, filter_param_b_uv=0.5)
            core.resize.Bicubic(_probe, width=64, height=64, format=vs.YUV420P8, **_uv)
            _UV_KW.update(_uv)
            _log("chroma kernel: Catmull-Rom (b=0, c=0.5)")
        except Exception:
            _log("chroma kernel option not supported, using default")

    _MODES_2S = ("full", "balanced", "half", "off")
    _MODES_3S = ("F5", "R4", "H2", "off")
    _MODES_TSUKE = ("S4", "F5")
    _MODES_PAN3 = ("duty", "steady", "full")
    _MODES_2S_GUARD = ("tsuke", "all", True, False)
    _MODES_NEO = ("static", "main", "both", "off")
    _MODES_LOCK = ("off", "main", "static", "both")
    _MODES_HOLD = ("active",)

    mode2 = Static2s
    mode3 = Static3s
    tsuke_mode = "S4" if TsukeMode == "S" else TsukeMode
    if mode2 not in _MODES_2S:
        raise ValueError(f"Static2s must be one of {_MODES_2S}, got {Static2s!r}")
    if mode3 not in _MODES_3S:
        raise ValueError(f"Static3s must be one of {_MODES_3S}, got {Static3s!r}")
    if tsuke_mode not in _MODES_TSUKE:
        raise ValueError(f"TsukeMode must be one of {_MODES_TSUKE}, got {TsukeMode!r}")
    if PlainPan3Mode not in _MODES_PAN3:
        raise ValueError(f"PlainPan3Mode must be one of {_MODES_PAN3}, got {PlainPan3Mode!r}")
    if PanDutyLookback not in ("auto", "short", "long"):
        raise ValueError(f"PanDutyLookback must be 'auto', 'short', or 'long', got {PanDutyLookback!r}")
    if Budget2sGuard not in _MODES_2S_GUARD:
        raise ValueError(f"Budget2sGuard must be one of {_MODES_2S_GUARD}, got {Budget2sGuard!r}")
    if NeoRIFELanes not in _MODES_NEO:
        raise ValueError(f"NeoRIFELanes must be one of {_MODES_NEO}, got {NeoRIFELanes!r}")
    if StaticLockMode not in _MODES_LOCK:
        raise ValueError(f"StaticLockMode must be one of {_MODES_LOCK}, got {StaticLockMode!r}")
    if MainLaneImpl not in ("merge", "rife"):
        raise ValueError(f"MainLaneImpl must be 'merge' or 'rife', got {MainLaneImpl!r}")
    if HoldModelMode not in _MODES_HOLD:
        raise ValueError(f"HoldModelMode must be one of {_MODES_HOLD}, got {HoldModelMode!r}")
    _hold_max_len = max(2, min(5, int(HoldMaxLen)))

    _raw_use_neo = bool(UseNeoRIFE)
    if UseNeoRIFE and NeoRIFELanes == "off":
        UseNeoRIFE = False
    if UseNeoRIFE and NeoRIFELanes in ("main", "both") and MainLaneImpl != "merge":
        raise ValueError("NeoRIFELanes='main'/'both' requires MainLaneImpl='merge'")

    has_akarin = hasattr(core, "akarin")
    has_trt = hasattr(core, "trt")
    has_trt_rtx = hasattr(core, "trt_rtx")
    _log(f"plugins: akarin={has_akarin}, trt={has_trt}, trt_rtx={has_trt_rtx}")
    if not has_akarin or (not has_trt and not has_trt_rtx):
        raise RuntimeError(f"Missing required plugin(s): akarin={has_akarin}, trt={has_trt}, trt_rtx={has_trt_rtx}")

    src_clip = video_in
    if Force8BitOutput:
        target_fmt = vs.YUV420P8
    elif src_clip.format.bits_per_sample >= 10:
        target_fmt = vs.YUV420P10
    else:
        target_fmt = vs.YUV420P8

    out_dither = OutputDither if OutputDither != "auto" else ("none" if target_fmt == vs.YUV420P10 else "ordered")

    if src_clip.format.id != target_fmt:
        src_clip = core.resize.Bilinear(
            src_clip,
            format=target_fmt,
            dither_type="ordered" if (target_fmt == vs.YUV420P8 and src_clip.format.bits_per_sample > 8) else "none",
        )

    src_w, src_h = src_clip.width, src_clip.height
    matrix_name = "709" if src_h >= 600 else "170m"  # decided on the FULL frame, before any crop

    src_full = src_clip
    src_full_w, src_full_h = src_w, src_h
    _crop_vals = (int(CropL), int(CropT), int(CropR), int(CropB))
    _crop_on = any(c != 0 for c in _crop_vals)
    if _crop_on:
        if any(c < 0 or c % 2 for c in _crop_vals):
            raise ValueError(f"Crop L/T/R/B must be even and >= 0, got {_crop_vals}")
        if src_w - _crop_vals[0] - _crop_vals[2] < 64 or src_h - _crop_vals[1] - _crop_vals[3] < 64:
            raise ValueError(f"Crop L/T/R/B {_crop_vals} leaves less than 64 px of active picture in {src_w}x{src_h}")
        src_clip = core.std.Crop(
            src_clip, left=_crop_vals[0], top=_crop_vals[1], right=_crop_vals[2], bottom=_crop_vals[3]
        )
        src_w, src_h = src_clip.width, src_clip.height
        _log(f"crop active: L/T/R/B={_crop_vals} -> active {src_w}x{src_h} inside {src_full_w}x{src_full_h}; bars restored from source at the end")
    _stat_max_w = int(CropStaticMaxW) if _crop_on else 0

    src_fps = (
        Fraction(src_clip.fps_num, src_clip.fps_den)
        if src_clip.fps_num > 0 and src_clip.fps_den > 0
        else Fraction(24000, 1001)
    )
    out_fps = (src_fps * 2).limit_denominator(1000000)
    fps_f = float(src_fps)

    if StaticScale != 1.0:
        _log(f"StaticScale={StaticScale} ignored: vsmlrt raises 'not supported' for scale != 1.0 on RIFE >= 4.7; using 1.0")
        StaticScale = 1.0

    _neo_onnx_path = _resolve_onnx_path(NeoRIFEPath) if UseNeoRIFE else None
    _has_vs_inf = hasattr(vsmlrt, "inference")
    _use_neo_main = bool(UseNeoRIFE and NeoRIFELanes in ("both", "main") and _neo_onnx_path and _has_vs_inf)
    _use_neo_static = bool(UseNeoRIFE and NeoRIFELanes in ("both", "static") and _neo_onnx_path and _has_vs_inf)
    _main_align = 64 if _use_neo_main else (128 if ModelID == 4251 else 64)
    _stat_align = 64 if _use_neo_static else (128 if ModelID == 4251 else 64)
    _main_can_s4 = bool(MainLaneImpl == "merge" and not _use_neo_main)

    _raw_limb_restrain = float(LimbRestrain)
    _eff_limb_restrain = 1.0 if (_use_neo_static and NeoRIFEAutoUniformT) else _raw_limb_restrain

    per_draw_2s = {"full": 3, "balanced": 2, "half": 1, "off": 0}
    per_draw_3s = {"F5": 5, "R4": 4, "H2": 2, "off": 0}
    infs_main = fps_f
    infs_2s = per_draw_2s[mode2] * fps_f / 2.0
    _tsuke_inf3 = (4 if tsuke_mode == "S4" else 5) if (mode3 != "off" and TsukePanCadence) else 0
    infs_3s = max(per_draw_3s[mode3], _tsuke_inf3) * fps_f / 3.0
    worst_static = max(infs_2s, infs_3s, 1.0)

    budget = GpuBudgetMPs * BudgetHeadroom
    _cands = [h for h in (1080, 960, 896, 832, 768, 704, 640) if h <= StaticMaxH] or [640]

    def _auto_static_h():
        for hh in _cands:
            if _padded_mp(_scaled_dims(src_w, src_h, hh, AlignMod64, _stat_max_w), _stat_align) * worst_static <= budget:
                return hh
        return _cands[-1]

    static_h = StaticRifeMaxH if StaticRifeMaxH > 0 else _auto_static_h()
    rife_wh = _scaled_dims(src_w, src_h, RifeMaxH, AlignMod64)
    stat_wh = _scaled_dims(src_w, src_h, static_h, AlignMod64, _stat_max_w)
    main_fit_wh = _fit_dims_even(src_w, src_h, rife_wh[0], rife_wh[1], PreserveAspectInInference)
    main_borders = _canvas_borders(main_fit_wh, rife_wh)

    _stat_mp = _padded_mp(stat_wh, _stat_align)
    _inf3_cap = budget / max(_stat_mp * (fps_f / 3.0), 1e-6)
    _inf2_cap = budget / max(_stat_mp * (fps_f / 2.0), 1e-6)
    _f3_fits = (_inf3_cap >= 5.0)
    _f2_fits = (_inf2_cap >= 3.0)
    _pan_cap = min(_inf3_cap, PanSustainMPs / max(_stat_mp * (fps_f / 3.0), 1e-6)) if Force3sGovernor else _inf3_cap
    _duty_3s = 0 if (not Budget3sGuard or _pan_cap >= 5.0 or _pan_cap <= 4.0) else max(2, int(-(-1.0 // (_pan_cap - 4.0))))
    _duty_2s = 0 if (not Budget2sGuard or _f2_fits or mode2 != "full") else max(1, int(1.0 // (3.0 - _inf2_cap)))
    _wants_f5 = (mode3 == "F5") or (mode3 != "off" and TsukePanCadence and tsuke_mode == "F5")
    _gov3_on = bool(Budget3sGuard and _wants_f5 and _pan_cap < 5.0)

    # Budget-aware uniform slot count K(L) for (p, L) timing model
    _inf_per_src_f = budget / max(_stat_mp * fps_f, 1e-6)
    _hold_k_map = {}
    for _LL in range(1, 6):
        _k_max = 2 * _LL - 1
        _k_fit = max(1, min(_k_max, int(math.floor(_LL * _inf_per_src_f + 1e-9))))
        if _LL == 2 and mode2 in per_draw_2s:
            _k_fit = min(_k_fit, max(1, per_draw_2s[mode2])) if mode2 != "off" else 0
        elif _LL == 3 and mode3 in per_draw_3s:
            _k_fit = min(_k_fit, max(1, per_draw_3s[mode3])) if mode3 != "off" else 0
        elif _LL >= 4 and mode3 == "off":
            _k_fit = 0
        _hold_k_map[_LL] = _k_fit

    _main_cuda_graph = (ModelID == 426 and not _use_neo_main) if MainCudaGraph == "auto" else bool(MainCudaGraph)

    _log(f"source -> {src_w}x{src_h} {src_clip.format.name} {src_clip.num_frames} frames @ {fps_f:.3f} fps | hybrid model={ModelID} fallback={FallbackModelID} use_neo={UseNeoRIFE}")
    _log(f"aspect-fit main content={main_fit_wh[0]}x{main_fit_wh[1]} canvas={rife_wh[0]}x{rife_wh[1]} (pad mod{_main_align}) borders L/T/R/B={main_borders}")
    _log(
        f"knobs: 2s={mode2} 3s={mode3} tsuke={tsuke_mode} adaptive={AdaptiveGov} shots={ShotProfiles} "
        f"holdModel={HoldModelMode}(maxL={_hold_max_len}, K={_hold_k_map}) "
        f"exactDissolve={ExactDissolveMerge}(minD={DissolveMinDiff:.3f},res={DissolveResPix:.3f},cov={DissolveMaxCov:.2f},ratio={DissolveMeanRatio:.2f},pk={DissolveMaxPeak:.3f},panGuard={ExactDissolvePanGuard}:{PanEvidenceMode}) "
        f"detail256={DetailRescue}({DetailRawThresh:.3f}/{DetailBlurFloor:.4f}) "
        f"lockDissolve={LockDissolveBypass}({LockDissolveDiff:.3f}/{LockDissolveRatio:.2f}) "
        f"popCopy={PopFrameCopy} smearCopy={SmearCopy} noiseFloor={AdaptiveNoiseFloor}(boil={LockBoilBypass}@{BoilLockThresh:.4f},cleanSnr={CleanSnrAdaptive}) "
        f"studioEven=(dark={DarkNormAdaptive},edge={EdgeDetailWeight},uv={ChromaDetDiff},bright={BrightNormAdaptive}/{BrightCoherentRescue}/p={BrightPersistGuard}) "
        f"hud={DiagHUD}(export={DiagExport}) lock={StaticLockMode}(tol={StaticLockTol},edge={StaticLockEdge},chroma={StaticLockChroma},panUnlock={LockUnlockOnPan}) "
        f"guards=(fade={FadeGuard},flash={FlashCopy},blurCov={BlurSpikeMinCov},sub={SubIgnoreBottomPct},tsukeParallax={TsukeParallax}) | "
        f"panLookback={PanDutyLookback} | budget {GpuBudgetMPs:.1f} x {BudgetHeadroom:.2f} = {budget:.1f} MP/s"
    )
    _log(f"lane 1s  RIFE      {rife_wh[0]}x{rife_wh[1]} (mod{_main_align}) {infs_main:5.1f} inf/s = {_padded_mp(rife_wh, _main_align) * infs_main:5.1f} MP/s")
    _log(f"lane 2s  Static    {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align}) {infs_2s:5.1f} inf/s = {_stat_mp * infs_2s:5.1f} MP/s [{mode2}]")
    _log(f"lane 3s  Static    {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align}) {infs_3s:5.1f} inf/s = {_stat_mp * infs_3s:5.1f} MP/s [{mode3}/tsuke={tsuke_mode}]")

    _pan_seq_long = (PanDutyLookback == "long") or (PanDutyLookback == "auto" and src_clip.num_frames < 10_000_000)
    _tsuke_uses_main_f5 = bool(tsuke_mode == "F5" and _use_neo_static and _main_can_s4)
    if _gov3_on:
        _duty_desc = (
            f"onset-locked F + duty 1/{_duty_3s} + R ({'360-hold' if _pan_seq_long else '6f mpv-safe'})"
            if (PlainPan3Mode == "duty" and _duty_3s > 0)
            else ("pure F (forced)" if PlainPan3Mode == "full" else "pure R (steady)")
        )
        _tsuke_gov_desc = "Main426 F(5)" if _tsuke_uses_main_f5 else "S(4)"
        _log(f"3s governor: forced={Force3sGovernor} pan cap={_pan_cap:.2f} (hw {_inf3_cap:.2f}) inf/draw @ {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align}) | tsuke={_tsuke_gov_desc} | Pan3={_duty_desc} | std F5 1/{GovStdDuty if ShotProfiles else 0} | static=R(4)")
    elif Budget3sGuard and _wants_f5:
        _log(f"3s governor: F(5) fits budget (cap={_inf3_cap:.2f} inf/draw), standing aside")
    if _duty_2s > 0:
        _log(f"2s governor: cap={_inf2_cap:.2f} inf/draw -> S2(tsuke)/R2(plain) duty 1/{_duty_2s} [{Budget2sGuard}]")
    _mp_of = lambda inf, per: inf * (fps_f / per) * _stat_mp
    if mode3 == "R4":
        _a3_plain = 4.0
    elif mode3 == "H2":
        _a3_plain = 2.0
    elif mode3 == "off":
        _a3_plain = 0.0
    else:
        _a3_plain = 5.0 if (not _gov3_on or PlainPan3Mode == "full") else 4.0 + (1.0 / _duty_3s if (PlainPan3Mode == "duty" and _duty_3s > 0) else 0.0)
    _a3_tsuke = 0.0 if mode3 == "off" else (5.0 if (_tsuke_uses_main_f5 and mode3 == "F5") else (4.0 if (tsuke_mode == "S4" or _gov3_on) else 5.0))
    _std_f = bool(PlainPan3Mode == "duty" and _duty_3s > 0 and ShotProfiles and GovStdDuty > 0)
    _a3_std = 5.0 if (not _gov3_on or PlainPan3Mode == "full") else ((4.0 + 1.0 / GovStdDuty) if _std_f else 4.0)
    _a2_tsuke = per_draw_2s[mode2] - ((1.0 / _duty_2s) if _duty_2s > 0 else 0.0)
    _a2_plain = per_draw_2s[mode2] if Budget2sGuard in ("tsuke", False) else _a2_tsuke
    _classes = {
        "3s plain-Pan3": _mp_of(_a3_plain, 3.0),
        "3s tsuke": _mp_of(_a3_tsuke, 3.0),
        "3s std-hold": _mp_of(_a3_std, 3.0),
        "2s tsuke": _mp_of(_a2_tsuke, 2.0),
        "2s plain": _mp_of(_a2_plain, 2.0),
    }
    _log("steady-state MP/s @ %dx%d: " % (stat_wh[0], stat_wh[1]) + " | ".join(f"{k} {v:.1f}" for k, v in _classes.items()) + f" (ceiling {budget:.1f})")

    backend_ns = getattr(vsmlrt, "BackendV2", vsmlrt.Backend)
    if UseTrtRtx and has_trt_rtx and hasattr(backend_ns, "TRT_RTX"):
        TRTBackend = backend_ns.TRT_RTX
        backend_name = "TRT_RTX"
    else:
        TRTBackend = backend_ns.TRT
        backend_name = "TRT"

    def _trt_kwargs(num_streams, cuda_graph):
        return _filter_kwargs(
            TRTBackend,
            dict(
                device_id=0,
                num_streams=num_streams,
                fp16=UseFP16,
                force_fp16=UseFP16,
                output_format=1,
                use_cuda_graph=cuda_graph,
                use_cublas=False,
                use_cudnn=False,
                static_shape=StaticShape,
                tf32=UseTF32,
                short_path=ShortPath,
                workspace=WorkspaceMB,
                builder_optimization_level=BuilderOptLevel,
                tiling_optimization_level=TilingOptLevel,
                l2_limit_for_tiling=L2LimitForTiling,
                max_aux_streams=MaxAuxStreams,
                engine_folder=EngineCacheDir,
                use_edge_mask_convolutions=True,
                use_jit_convolutions=True,
            ),
        )

    trt_main_kwargs = _trt_kwargs(MainNumStreams, _main_cuda_graph)
    trt_static_kwargs = _trt_kwargs(StaticNumStreams, StaticCudaGraph)
    _log(f"backend={backend_name} main={trt_main_kwargs}")
    _log(f"backend={backend_name} static={trt_static_kwargs}")
    if UseNeoRIFE:
        _log(f"NeoRIFE: lanes={NeoRIFELanes} invert_t={NeoRIFEInvertT} auto_uniform_t={NeoRIFEAutoUniformT} (eff_restrain={_eff_limb_restrain:.2f}) path={_neo_onnx_path or 'NOT FOUND (falling back to ModelID)'}")
    else:
        _log(f"NeoRIFE OFF -> using occlusion-gated RIFEMerge({ModelID}) on static lane @ {stat_wh[0]}x{stat_wh[1]} (mod{_stat_align})")

    def _new_backend(kwargs):
        return TRTBackend(**kwargs)

    def _run_lane_interp(tag, clip_a, clip_b, mask, trt_kwargs, scale, use_neo):
        node = None
        impl = f"RIFEMerge({ModelID})"
        if use_neo:
            try:
                _t0 = time.perf_counter()
                _neo_mask = core.akarin.Expr([mask], "1.0 x -") if NeoRIFEInvertT else mask
                _log(f"building {tag} NeoRIFE node via vsmlrt.inference @ {clip_a.width}x{clip_a.height} (invert_t={NeoRIFEInvertT}, force_fp16=False)...")
                node = vsmlrt.inference(
                    clips=[clip_a, clip_b, _neo_mask],
                    network_path=_neo_onnx_path,
                    input_name="input",
                    backend=_new_backend(_filter_kwargs(TRTBackend, {**trt_kwargs, "force_fp16": False})),
                )
                if node is not None:
                    impl = "NeoRIFE"
                    _log(f"{tag} {impl} node created OK in {time.perf_counter() - _t0:.2f}s (GIL-free)")
            except Exception:
                _log(f"WARNING: {tag} NeoRIFE FAILED, falling back to RIFEMerge({ModelID}):\n" + traceback.format_exc())
                node = None
        if node is None:
            _models = [ModelID] if FallbackModelID in (None, ModelID) else [ModelID, FallbackModelID]
            for _mi, _mid in enumerate(_models):
                try:
                    _t0 = time.perf_counter()
                    _log(f"building {tag} RIFEMerge({_mid}) node @ {clip_a.width}x{clip_a.height}...")
                    node = _call_filtered(
                        vsmlrt.RIFEMerge,
                        clipa=clip_a,
                        clipb=clip_b,
                        mask=mask,
                        scale=scale,
                        model=_mid,
                        backend=_new_backend(trt_kwargs),
                        video_player=True,
                        _implementation=2,
                    )
                    impl = f"RIFEMerge({_mid})"
                    if _mi > 0:
                        _log(f"WARNING: {tag} primary model {ModelID} failed; running fallback {impl} instead!")
                    _log(f"{tag} {impl} node created OK in {time.perf_counter() - _t0:.2f}s (GIL-free)")
                    break
                except Exception:
                    _log(f"{tag} RIFEMerge({_mid}) FAILED:\n" + traceback.format_exc())
                    if _mi == len(_models) - 1:
                        raise
        return node, impl

    src_2x = core.std.AssumeFPS(
        core.std.Interleave([src_clip, src_clip]),
        fpsnum=out_fps.numerator,
        fpsden=out_fps.denominator,
    )
    target_len = src_2x.num_frames
    # Main lane RGBH/RIFEMerge node is built after meta_2x below so Tsuke S4 can dynamically steer Main AOft/BOft/MaskIdx with zero extra TRT engines.

    # --- Golden 128x72 Detector + 256x144 Lineart/Detail Rescue + Studio-Even Normalization + Chroma U/V ---
    det_y = core.std.ShufflePlanes(src_clip, 0, vs.GRAY)
    sub_crop = min(max(0, (int(src_h * SubIgnoreBottomPct) // 2) * 2), max(0, src_h - 64))
    det_src = core.std.Crop(det_y, bottom=sub_crop) if sub_crop > 0 else det_y
    det_yuv_src = core.std.Crop(src_clip, bottom=sub_crop) if sub_crop > 0 else src_clip
    det_unblur = core.resize.Bilinear(det_src, width=128, height=72, format=vs.GRAYS)
    det_base = core.std.BoxBlur(det_unblur, hradius=1, vradius=1)
    det_next = _shift_forward(det_base, 1)
    det_prev = _shift_backward(det_base, 1)
    det_lum = core.std.PlaneStats(det_base, prop="L")
    det_mean = core.std.PlaneStats(det_base, det_next, prop="D")
    det_mean = core.akarin.PropExpr(
        clips=[det_mean, det_lum, _shift_forward(det_lum, 1)],
        dict=lambda: dict(
            DDiff="x.DDiff",
            LShift="y.LAverage z.LAverage - abs",
            LAvgPair="y.LAverage z.LAverage + 0.5 *",
        ),
    )
    det_mean_m1 = _shift_backward(det_mean, 1)
    det_mean_p1 = _shift_forward(det_mean, 1)

    det_diff = core.akarin.Expr(clips=[det_base, det_next], expr="x y - abs")
    det_blk = core.std.PlaneStats(det_diff, prop="B")
    det_raw_diff = core.akarin.Expr(clips=[det_unblur, _shift_forward(det_unblur, 1)], expr="x y - abs")
    det_raw_blk = core.std.PlaneStats(det_raw_diff, prop="R")
    det_cov = core.std.PlaneStats(
        core.akarin.Expr(clips=[det_diff], expr=f"x {PanPixThresh:.6f} > 1 0 ?"),
        prop="P",
    )
    det_cov_hi = (
        core.std.PlaneStats(
            core.akarin.Expr(clips=[det_diff], expr=f"x {PanNoisePixThresh:.6f} > 1 0 ?"),
            prop="PH",
        )
        if AdaptiveNoiseFloor else None
    )
    det_mcov = (
        core.std.PlaneStats(core.akarin.Expr(clips=[det_diff], expr=f"x {StaticThresh:.6f} > 1 0 ?"), prop="MC")
        if BlurSpikeMinCov > 0.0 else None
    )

    det_uv_blk = None
    if ChromaDetDiff and det_yuv_src.format.num_planes >= 3:
        try:
            det_u = core.resize.Bilinear(core.std.ShufflePlanes(det_yuv_src, 1, vs.GRAY), width=128, height=72, format=vs.GRAYS)
            det_v = core.resize.Bilinear(core.std.ShufflePlanes(det_yuv_src, 2, vs.GRAY), width=128, height=72, format=vs.GRAYS)
            det_uv_diff = core.akarin.Expr(
                clips=[det_u, _shift_forward(det_u, 1), det_v, _shift_forward(det_v, 1)],
                expr="x y - abs z a - abs max",
            )
            det_uv_blk = core.std.PlaneStats(det_uv_diff, prop="CUV")
            _log(f"chroma U/V detector active (scale={ChromaMotScale:.2f} @ 128x72)")
        except Exception:
            det_uv_blk = None
            _log("chroma U/V detector FAILED, continuing luma-only:\n" + traceback.format_exc())

    _smear_on = bool(SmearCopy)
    _pop_on = bool(PopFrameCopy)
    det_lin_blk = det_lin_cov = None
    if ExactDissolveMerge or _smear_on:
        det_lin_res = core.akarin.Expr(clips=[det_base, det_prev, det_next], expr="x y z + 0.5 * - abs")
        det_lin_blk = core.std.PlaneStats(det_lin_res, prop="DM")
        if ExactDissolveMerge:
            det_lin_cov = core.std.PlaneStats(
                core.akarin.Expr(clips=[det_lin_res], expr=f"x {DissolveResPix:.6f} > 1 0 ?"),
                prop="DC",
            )
            _log(f"exact dissolve midpoint test active (DDiff>={DissolveMinDiff:.3f}, resPix<={DissolveResPix:.3f}, cov<={DissolveMaxCov:.2f}, ratio<={DissolveMeanRatio:.2f}, peak<={DissolveMaxPeak:.3f})")

    det_new_cov = None
    if _smear_on:
        # v16.77 diagnostic only (no behaviour change): SNAverage = fraction of 128x72 cells where frame n differs from BOTH n-1 and n+1 by >= 0.03.
        # A single-frame hold between phase-offset layered cadences is a mosaic of its neighbours -> ~0; a real smear introduces new drawing -> larger.
        det_new_cov = core.std.PlaneStats(
            core.akarin.Expr(clips=[det_base, det_prev, det_next], expr="x y - abs x z - abs min 0.030000 >= 1 0 ?"),
            prop="SN",
        )

    det_skip_blk = det_skip_c = None
    if AdaptiveNoiseFloor or _smear_on or _pop_on:
        det_skip_diff = core.akarin.Expr(clips=[det_base, _shift_forward(det_base, 2)], expr="x y - abs")
        det_skip_blk = core.std.PlaneStats(det_skip_diff, prop="K")
        det_skip_c = _shift_backward(det_skip_blk, 1)

    det_hi_blk = None
    det_edge_blk = None
    if DetailRescue or EdgeDetailWeight:
        det_hi_unblur = core.resize.Bilinear(det_src, width=256, height=144, format=vs.GRAYS)
        det_hi_next = _shift_forward(det_hi_unblur, 1)
        if DetailRescue:
            det_hi_diff = core.akarin.Expr(clips=[det_hi_unblur, det_hi_next], expr="x y - abs")
            det_hi_blk = core.std.PlaneStats(det_hi_diff, prop="H")
            _log(f"256x144 wide-shot blink/lip rescue active (HMax>={DetailRawThresh:.3f}, RMax>={DetailBlurFloor:.4f})")
        if EdgeDetailWeight:
            _avg9_x = "x[-1,-1] x[0,-1] + x[1,-1] + x[-1,0] + x + x[1,0] + x[-1,1] + x[0,1] + x[1,1] + 9 /"
            _avg9_y = "y[-1,-1] y[0,-1] + y[1,-1] + y[-1,0] + y + y[1,0] + y[-1,1] + y[0,1] + y[1,1] + 9 /"
            _edge_diff_expr = f"{_avg9_x} x - abs {_avg9_y} y - abs max 0.025 > x y - abs 0 ?"
            det_edge_diff = core.akarin.Expr(clips=[det_hi_unblur, det_hi_next], expr=_edge_diff_expr)
            det_edge_blk = core.std.PlaneStats(det_edge_diff, prop="E")
            _log(f"256x144 edge-weighted lineart diff active (EMax>={EdgeDetailThresh:.3f})")

    # --- v16.51 Global 2D Half-Pel Shift Probe (PanShiftDrop / PanShiftCov0 aligned with det_cov[n]: F[n]->F[n+1]) ---
    _guard_wants_shift = bool(ExactDissolveMerge and (ExactDissolvePanGuard or PanGuardDiag) and PanEvidenceMode in ("shift", "hybrid"))
    _lazy_pan_shift = bool(not (DiagExport or PanShiftAlways))
    det_shift = None
    if PanShiftProbe or _guard_wants_shift:
        try:
            _sh_pairs = set()
            _sh_max = max(1, int(PanShiftMax))
            for _h in range(-_sh_max, _sh_max + 1):
                if _h != 0:
                    _sh_pairs.add((_h, 0))
                    _sh_pairs.add((0, _h))
            if PanShiftBank == "quincunx2d":
                if _sh_max < 8:
                    _sh_fast = _sh_max + 2
                    for _fh in (-_sh_fast, _sh_fast):
                        _sh_pairs.add((_fh, 0))
                        _sh_pairs.add((0, _fh))
                _dmax = max(1, min(2, _sh_max // 2))
                for _dx in range(-_dmax, _dmax + 1):
                    for _dy in range(-_dmax, _dmax + 1):
                        if _dx != 0 and _dy != 0:
                            _sh_pairs.add((_dx * 2, _dy * 2))
                for _hx in (-3, -1, 1, 3):
                    for _hy in (-3, -1, 1, 3):
                        if abs(_hx) <= _sh_max and abs(_hy) <= _sh_max:
                            _sh_pairs.add((_hx, _hy))
            _sh_sorted = sorted(_sh_pairs, key=lambda p_: (abs(p_[0]) + abs(p_[1]), abs(p_[0]), abs(p_[1]), p_[0], p_[1]))
            _sh_cands = []
            for _idx_s, (_hx, _hy) in enumerate(_sh_sorted):
                _sx = -_hx / 2.0
                _sy = -_hy / 2.0
                _lx = int(math.floor(_sx))
                _ly = int(math.floor(_sy))
                _fx = (_sx - _lx) != 0
                _fy = (_sy - _ly) != 0
                if not _fx and not _fy:
                    _smp = f"x[{_lx},{_ly}]"
                elif _fx and not _fy:
                    _smp = f"x[{_lx},{_ly}] x[{_lx + 1},{_ly}] + 0.5 *"
                elif not _fx and _fy:
                    _smp = f"x[{_lx},{_ly}] x[{_lx},{_ly + 1}] + 0.5 *"
                else:
                    _smp = f"x[{_lx},{_ly}] x[{_lx + 1},{_ly}] + x[{_lx},{_ly + 1}] + x[{_lx + 1},{_ly + 1}] + 0.25 *"
                _pn = f"SX{_idx_s}"
                _cand = core.std.PlaneStats(
                    core.akarin.Expr(clips=[det_base, det_next], expr=f"y {_smp} - abs {PanPixThresh:.6f} > 1 0 ?"),
                    prop=_pn,
                )
                _sh_cands.append((_cand, _pn, _hx, _hy))
            det_shift = core.akarin.PropExpr(
                clips=[det_cov],
                dict=lambda: dict(PanShiftBest="x.PAverage", PanShiftCov0="x.PAverage", PanShiftHx="0", PanShiftHy="0"),
            )
            _sh_syms = "xyzabcde"
            for _b in range(0, len(_sh_cands), 7):
                _chunk = _sh_cands[_b:_b + 7]
                _min_expr = "x.PanShiftBest " + " ".join(f"{_sh_syms[_j]}.{_pn}Average min" for _j, (_, _pn, _, _) in enumerate(_chunk, 1))
                _hx_expr = "x.PanShiftBest mb! x.PanShiftHx mx! " + " ".join(
                    f"{_sh_syms[_j]}.{_pn}Average v! v@ mb@ < c! c@ v@ mb@ ? mb! c@ {_hx} mx@ ? mx!"
                    for _j, (_, _pn, _hx, _) in enumerate(_chunk, 1)
                ) + " mx@"
                _hy_expr = "x.PanShiftBest mb! x.PanShiftHy my! " + " ".join(
                    f"{_sh_syms[_j]}.{_pn}Average v! v@ mb@ < c! c@ v@ mb@ ? mb! c@ {_hy} my@ ? my!"
                    for _j, (_, _pn, _, _hy) in enumerate(_chunk, 1)
                ) + " my@"
                det_shift = core.akarin.PropExpr(
                    clips=[det_shift] + [_c for _c, _, _, _ in _chunk],
                    dict=lambda _me=_min_expr, _xe=_hx_expr, _ye=_hy_expr: dict(PanShiftBest=_me, PanShiftHx=_xe, PanShiftHy=_ye),
                )
            _sx_scale = 0.5 * (float(det_src.width) / 128.0)
            _sy_scale = 0.5 * (float(det_src.height) / 72.0)
            det_shift = core.akarin.PropExpr(
                clips=[det_shift],
                dict=lambda: dict(
                    PanShiftDrop="1 x.PanShiftBest x.PanShiftCov0 0.0001 max / - 0 max",
                    PanShiftPxX=f"x.PanShiftHx {_sx_scale:.6f} *",
                    PanShiftPxY=f"x.PanShiftHy {_sy_scale:.6f} *",
                ),
            )
            _log(f"pan shift probe active ({len(_sh_cands)} candidates bank={PanShiftBank} @128x72, eval={'lazy:ExactDissolve' if _lazy_pan_shift else 'always'})")
        except Exception:
            det_shift = None
            _log("pan shift probe FAILED, continuing without it:\n" + traceback.format_exc())

    # --- v16.51 Unified Bright-Region Micro-Motion Branch (256x144: BRMax/BEMax boost + 5x5 signed BoxBlur coherence + bilateral AND skip-2) ---
    det_bright = None
    _bright_any = bool(BrightNormAdaptive or BrightCoherentRescue)
    if _bright_any or BrightPersistGuard:
        try:
            _bhi = det_hi_unblur if (DetailRescue or EdgeDetailWeight) else core.resize.Bilinear(det_src, width=256, height=144, format=vs.GRAYS)
            _bhi1 = det_hi_next if (DetailRescue or EdgeDetailWeight) else _shift_forward(_bhi, 1)
            _bhi2 = _shift_forward(_bhi, 2)
            _br_loc = core.std.BoxBlur(_bhi, hradius=2, vradius=2)
            _br_loc1 = _shift_forward(_br_loc, 1)
            _br_loc2 = _shift_forward(_br_loc, 2)
            _br_setup = (
                f"z a + 0.5 * lp! "
                f"1.0 {max(0.0, BrightNormMaxGain - 1.0):.6f} "
                f"lp@ {BrightNormRefLuma:.6f} - {max(0.01, BrightClipLevel - BrightNormRefLuma):.6f} / 0 max 1 min * + bg!"
            )
            _br_gate = f"lp@ {BrightNormRefLuma:.6f} >= x y max {BrightClipLevel:.6f} <= *"
            _br_diff_expr = f"{_br_setup} {_br_gate} x y - abs bg@ * 0 ?"
            _br_blk = core.std.PlaneStats(core.akarin.Expr(clips=[_bhi, _bhi1, _br_loc, _br_loc1], expr=_br_diff_expr), prop="BR")
            _avg9_x = "x[-1,-1] x[0,-1] + x[1,-1] + x[-1,0] + x + x[1,0] + x[-1,1] + x[0,1] + x[1,1] + 9 /"
            _avg9_y = "y[-1,-1] y[0,-1] + y[1,-1] + y[-1,0] + y + y[1,0] + y[-1,1] + y[0,1] + y[1,1] + 9 /"
            _br_edge_expr = (
                f"{_br_setup} {_br_gate} "
                f"{_avg9_x} x - abs {_avg9_y} y - abs max bg@ * 0.025 > "
                f"* x y - abs bg@ * 0 ?"
            )
            _be_blk = core.std.PlaneStats(core.akarin.Expr(clips=[_bhi, _bhi1, _br_loc, _br_loc1], expr=_br_edge_expr), prop="BE")
            _bk_fwd = core.std.PlaneStats(core.akarin.Expr(clips=[_bhi, _bhi2, _br_loc, _br_loc2], expr=_br_diff_expr), prop="BK")
            _bk_prv = _shift_backward(_bk_fwd, 1)

            # Signed 5x5 BoxBlur(2,2) coherence on 17x17 local bright mask
            _bloc = core.std.BoxBlur(core.akarin.Expr(clips=[_bhi, _bhi1], expr="x y + 0.5 *"), hradius=8, vradius=8)
            _bsd1 = core.std.BoxBlur(core.akarin.Expr(clips=[_bhi, _bhi1], expr="y x -"), hradius=2, vradius=2)
            _bsd2 = core.std.BoxBlur(core.akarin.Expr(clips=[_bhi, _bhi2], expr="y x -"), hradius=2, vradius=2)
            _bc_gate = f"y {BrightNormRefLuma:.6f} >= * z a max {BrightClipLevel:.6f} <= *"
            _bc1_blk = core.std.PlaneStats(core.akarin.Expr(clips=[_bsd1, _bloc, _bhi, _bhi1], expr=f"x abs {_bc_gate}"), prop="BC1")
            _bc2_fwd = core.std.PlaneStats(core.akarin.Expr(clips=[_bsd2, _bloc, _bhi, _bhi1], expr=f"x abs {_bc_gate}"), prop="BC2")
            _bc2_prv = _shift_backward(_bc2_fwd, 1)

            det_bright = core.akarin.PropExpr(
                clips=[_br_blk, _be_blk, _bk_fwd, _bk_prv, _bc1_blk, _bc2_fwd, _bc2_prv],
                dict=lambda: dict(
                    BRMax="x.BRMax",
                    BEMax="y.BEMax",
                    BKFwdMax="z.BKMax",
                    BKPrvMax="a.BKMax",
                    BC1Max="b.BC1Max",
                    BC1Average="b.BC1Average",
                    BC2FwdMax="c.BC2Max",
                    BC2PrvMax="d.BC2Max",
                ),
            )
            _br_need_always = bool(DiagExport or (DiagHUD and DiagHUDProfile == "bright"))
            if not _br_need_always:
                _br_bmax_base = max(NoiseFloorMaxB, StaticThresh) if AdaptiveNoiseFloor else StaticThresh
                _br_bmax_ceil = _br_bmax_base * (1.5 if BlurSpikeMinCov > 0.0 else 1.0) + 0.0005
                _br_fast = core.akarin.PropExpr(
                    clips=[core.std.BlankClip(_bhi, length=src_clip.num_frames)],
                    dict=lambda: dict(
                        BRMax="0.0", BEMax="0.0", BKFwdMax="0.0", BKPrvMax="0.0",
                        BC1Max="0.0", BC1Average="0.0", BC2FwdMax="0.0", BC2PrvMax="0.0",
                    ),
                )
                det_bright = core.akarin.Select(
                    clip_src=[_br_fast, det_bright],
                    prop_src=[det_blk],
                    expr=f"x.BMax {_br_bmax_ceil:.6f} <= 1 0 ?",
                )
            _log(
                f"bright-region rescue active (norm={BrightNormAdaptive}@{BrightNormRefLuma:.2f}x{BrightNormMaxGain:.2f}, "
                f"coh5x5={BrightCoherentRescue}@{BrightCohThresh:.3f}, persistAND={BrightPersistGuard}@{BrightPersistRatio:.2f}, clip<={BrightClipLevel:.3f}, eval={'always' if _br_need_always else f'lazy:BMax<={_br_bmax_ceil:.4f}'})"
            )
        except Exception:
            det_bright = None
            _log("bright-region rescue FAILED, continuing without it:\n" + traceback.format_exc())

    has_sc_detect = bool(UseSCDetect and hasattr(core, "misc") and hasattr(core.misc, "SCDetect"))
    det_sc = None
    if has_sc_detect:
        try:
            det_sc = core.misc.SCDetect(
                core.resize.Bilinear(det_src, width=128, height=72, format=vs.GRAY8),
                threshold=SCDetectThresh,
            )
            _log(f"structural scene cut guard: misc.SCDetect(threshold={SCDetectThresh:.2f}) active")
        except Exception:
            has_sc_detect = False
            _log("misc.SCDetect failed, using akarin cut guard:\n" + traceback.format_exc())

    det_mean_m2 = _shift_backward(det_mean, 2)
    det_mean_m3 = _shift_backward(det_mean, 3)
    det_mean_p2 = _shift_forward(det_mean, 2)
    det_mean_p3 = _shift_forward(det_mean, 3)

    det_cut_in = core.akarin.PropExpr(
        clips=[det_mean_m1, det_mean_m2, det_mean_m3, det_mean_p1, det_mean_p2, det_mean_p3],
        dict=lambda: dict(
            PrevMot=f"x.DDiff {PanInertiaThresh:.6f} >= y.DDiff {PanInertiaThresh:.6f} >= + z.DDiff {PanInertiaThresh:.6f} >= + 0 >",
            NextMot=f"a.DDiff {PanInertiaThresh:.6f} >= b.DDiff {PanInertiaThresh:.6f} >= + c.DDiff {PanInertiaThresh:.6f} >= + 0 >",
        ),
    )
    _inertia_cad = "y.PrevMot y.NextMot *"
    if has_sc_detect:
        _sc_flag = "z._SceneChangeNext 0 > 1 0 ?"
        _is_cut = f"x.DDiff {SceneChangeThresh:.6f} >= {_sc_flag} 1 {_inertia_cad} - + 0 > * x.DDiff {OrbitCutCeiling:.6f} >= + 0 >"
        _not_cut_pre = f"1 {_is_cut} -"
        _cut_clips = [det_mean, det_cut_in, det_sc]
    else:
        _soft_block = f"x.DDiff {SceneChangeThresh:.6f} >= 1 {_inertia_cad} - *"
        _not_cut_pre = f"x.DDiff {HardCutThresh:.6f} < 1 {_soft_block} - *"
        _cut_clips = [det_mean, det_cut_in]

    det_cut = core.akarin.PropExpr(clips=_cut_clips, dict=lambda: dict(NotCut=_not_cut_pre))

    if AdaptiveNoiseFloor:
        _q_expr = (
            f"x.BMax {NoiseFloorMaxB:.6f} <= a.DDiff 0.012 <= * "
            f"b.KMax x.BMax y.BMax max 1.38 * 0.002 max <= * "
            f"b.KAverage a.DDiff 0.002 max 1.45 * <= * q! "
        )
        det_q = core.akarin.PropExpr(
            clips=[det_blk, _shift_backward(det_blk, 1), det_raw_blk, det_mean, det_skip_c],
            dict=lambda: dict(
                SampleB=f"{_q_expr} q@ x.BMax 0.0001 max 1.0 ?",
                SampleR=f"{_q_expr} q@ z.RMax 0.0001 max 1.0 ?",
                NotCut=f"a.DDiff {SceneChangeThresh:.6f} <",
            ),
        )
        _sb_m1 = "N 1 >= y.NotCut * y.SampleB 1.0 ?"
        _sb_m2 = "N 2 >= y.NotCut * z.NotCut * z.SampleB 1.0 ?"
        _sb_m3 = "N 3 >= y.NotCut * z.NotCut * a.NotCut * a.SampleB 1.0 ?"
        _sb_p1 = "x.NotCut b.SampleB 1.0 ?"
        _sb_p2 = "x.NotCut b.NotCut * c.SampleB 1.0 ?"
        _sb_p3 = "x.NotCut b.NotCut * c.NotCut * d.SampleB 1.0 ?"
        _sr_m1 = "N 1 >= y.NotCut * y.SampleR 1.0 ?"
        _sr_m2 = "N 2 >= y.NotCut * z.NotCut * z.SampleR 1.0 ?"
        _sr_m3 = "N 3 >= y.NotCut * z.NotCut * a.NotCut * a.SampleR 1.0 ?"
        _sr_p1 = "x.NotCut b.SampleR 1.0 ?"
        _sr_p2 = "x.NotCut b.NotCut * c.SampleR 1.0 ?"
        _sr_p3 = "x.NotCut b.NotCut * c.NotCut * d.SampleR 1.0 ?"
        det_nf = core.akarin.PropExpr(
            clips=[
                det_q,
                _shift_backward(det_q, 1), _shift_backward(det_q, 2), _shift_backward(det_q, 3),
                _shift_forward(det_q, 1), _shift_forward(det_q, 2), _shift_forward(det_q, 3),
            ],
            dict=lambda: dict(
                NoiseFloorB=f"x.SampleB {_sb_m1} min {_sb_m2} min {_sb_m3} min {_sb_p1} min {_sb_p2} min {_sb_p3} min nf! nf@ 0.5 < nf@ 0.0 ?",
                NoiseFloorR=f"x.SampleR {_sr_m1} min {_sr_m2} min {_sr_m3} min {_sr_p1} min {_sr_p2} min {_sr_p3} min nf! nf@ 0.5 < nf@ 0.0 ?",
            ),
        )
        _log(f"shot-adaptive noise/boil floor active (maxB={NoiseFloorMaxB:.4f}, maxR={NoiseFloorMaxR:.4f}, cleanSnr={CleanSnrAdaptive}@{CleanStaticThresh:.4f}, lockBoil={LockBoilBypass}@{BoilLockThresh:.4f}, cut-isolated)")
    else:
        det_nf = core.akarin.PropExpr(clips=[det_blk], dict=lambda: dict(NoiseFloorB="0.0", NoiseFloorR="0.0"))

    _clip_syms = "xyzabcdefghijklm"
    _det_raw_clips = [det_blk, det_raw_blk, det_nf, det_mean]
    # x=det_blk, y=det_raw_blk, z=det_nf, a=det_mean
    if DarkNormAdaptive:
        _dg_ramp = f"{DarkNormRefLuma:.6f} a.LAvgPair - {max(0.01, DarkNormRefLuma - 0.08):.6f} / 0 max 1 min"
        _dg_atten = "1 z.NoiseFloorB 0.002 - 0 max 0.006 / 1 min -"
        _dg_raw_calc = f"1.0 {max(0.0, DarkNormMaxGain - 1.0):.6f} {_dg_ramp} * {_dg_atten} * +"
    else:
        _dg_raw_calc = "1.0"

    if AdaptiveNoiseFloor and CleanSnrAdaptive:
        _clean_raw_b = f"z.NoiseFloorB 0 > z.NoiseFloorB {CleanSnrMult:.4f} * {CleanStaticThresh:.6f} max {StaticThresh:.6f} min {StaticThresh:.6f} ?"
        _nf_b_raw = f"{_clean_raw_b} dg@ / {CleanStaticThresh * 0.65:.6f} max z.NoiseFloorB 1.40 * max {NoiseFloorMaxB:.6f} min"
    elif AdaptiveNoiseFloor:
        _nf_b_raw = f"{StaticThresh:.6f} dg@ / {CleanStaticThresh * 0.65:.6f} max z.NoiseFloorB 1.40 * max {NoiseFloorMaxB:.6f} min"
    else:
        _nf_b_raw = f"{StaticThresh:.6f} dg@ /"

    _nf_r_close = (
        f"{CloseupRawThresh:.6f} dg@ / z.NoiseFloorR 1.40 * max {NoiseFloorMaxR:.6f} min"
        if AdaptiveNoiseFloor else f"{CloseupRawThresh:.6f} dg@ /"
    )
    _nf_r_det = (
        f"{DetailRawThresh:.6f} dg@ / z.NoiseFloorR 2.00 * max {NoiseFloorMaxR:.6f} min"
        if AdaptiveNoiseFloor else f"{DetailRawThresh:.6f} dg@ /"
    )

    if det_mcov is not None:
        _mcov_sym = _clip_syms[len(_det_raw_clips)]
        _det_raw_clips.append(det_mcov)
        _weak_blur = f"x.BMax {_nf_b_raw} > {_mcov_sym}.MCAverage {BlurSpikeMinCov:.6f} >= x.BMax {_nf_b_raw} 1.5 * > + 0 > *"
    else:
        _weak_blur = f"x.BMax {_nf_b_raw} >"

    _hi_mot = "0"
    if det_hi_blk is not None:
        _hi_sym = _clip_syms[len(_det_raw_clips)]
        _det_raw_clips.append(det_hi_blk)
        _hi_mot = f"{_hi_sym}.HMax {_nf_r_det} >= y.RMax {DetailBlurFloor:.6f} dg@ / >= *"

    _edge_mot = "0"
    if det_edge_blk is not None:
        _edge_sym = _clip_syms[len(_det_raw_clips)]
        _det_raw_clips.append(det_edge_blk)
        _nf_e_det = f"{EdgeDetailThresh:.6f} dg@ / z.NoiseFloorR 1.60 * max" if AdaptiveNoiseFloor else f"{EdgeDetailThresh:.6f} dg@ /"
        _edge_mot = f"{_edge_sym}.EMax {_nf_e_det} >="

    _cuv_mot = "0"
    if det_uv_blk is not None:
        _cuv_sym = _clip_syms[len(_det_raw_clips)]
        _det_raw_clips.append(det_uv_blk)
        _nf_uv_det = f"{CloseupRawThresh:.6f} z.NoiseFloorB 2.00 * max" if AdaptiveNoiseFloor else f"{CloseupRawThresh:.6f}"
        _cuv_mot = f"{_cuv_sym}.CUVMax {ChromaMotScale:.4f} * {_nf_uv_det} >"

    _br_mot_total = "0"
    _br_dbg_props = dict(
        BRMax="0.0", BEMax="0.0", BC1Max="0.0", BC1Average="0.0", BC2FwdMax="0.0", BC2PrvMax="0.0",
        BrightCand="0", BrightPersistOK="1", BrightMot="0",
    )
    if det_bright is not None:
        _br_sym = _clip_syms[len(_det_raw_clips)]
        _det_raw_clips.append(det_bright)
        _bg_atten = "1 z.NoiseFloorB 0.002 - 0 max 0.006 / 1 min -"
        _bg_cancel = f"1.0 {max(0.0, BrightNormMaxGain - 1.0):.6f} 1 {_bg_atten} - * +"
        _br_raw_base = f"{DetailRawThresh:.6f} z.NoiseFloorR 2.00 * max {NoiseFloorMaxR:.6f} min" if AdaptiveNoiseFloor else f"{DetailRawThresh:.6f}"
        _br_edge_base = f"{EdgeDetailThresh:.6f} z.NoiseFloorR 1.60 * max" if AdaptiveNoiseFloor else f"{EdgeDetailThresh:.6f}"
        _br_raw_th = f"{_br_raw_base} {_bg_cancel} *"
        _br_edge_th = f"{_br_edge_base} {_bg_cancel} *"
        _br_cand = f"{_br_sym}.BRMax {_br_raw_th} >= {_br_sym}.BEMax {_br_edge_th} >= + 0 >"
        _br_peak = f"{_br_sym}.BRMax {_br_sym}.BEMax max"
        _br_pok = (
            f"{_br_sym}.BKFwdMax {_br_peak} {BrightPersistRatio:.4f} * >= "
            f"N 0 = {_br_sym}.BKPrvMax {_br_peak} {BrightPersistRatio:.4f} * >= + 0 > *"
        )
        _br_norm_expr = f"{_br_cand} {_br_pok} *" if BrightPersistGuard else _br_cand

        _bc_th = (
            f"{float(BrightCohThresh):.6f} z.NoiseFloorB 2.20 * max z.NoiseFloorR 0.75 * max"
            if AdaptiveNoiseFloor else f"{float(BrightCohThresh):.6f}"
        )
        _bc_cand = f"{_br_sym}.BC1Max {_bc_th} >="
        _bc_pok = (
            f"{_br_sym}.BC2FwdMax {_br_sym}.BC1Max {BrightPersistRatio:.4f} * >= "
            f"N 0 = {_br_sym}.BC2PrvMax {_br_sym}.BC1Max {BrightPersistRatio:.4f} * >= + 0 > *"
        )
        _bc_expr = f"{_bc_cand} {_bc_pok} *" if BrightPersistGuard else _bc_cand

        _p_norm = _br_norm_expr if BrightNormAdaptive else "0"
        _p_coh = _bc_expr if BrightCoherentRescue else "0"
        _br_mot_expr = f"{_p_norm} {_p_coh} + 0 >"
        _br_mot_total = _br_mot_expr if _bright_any else "0"
        _br_dbg_props = dict(
            BRMax=f"{_br_sym}.BRMax",
            BEMax=f"{_br_sym}.BEMax",
            BC1Max=f"{_br_sym}.BC1Max",
            BC1Average=f"{_br_sym}.BC1Average",
            BC2FwdMax=f"{_br_sym}.BC2FwdMax",
            BC2PrvMax=f"{_br_sym}.BC2PrvMax",
            BrightCand=f"{_br_cand} {_bc_cand} + 0 >",
            BrightPersistOK=f"{_br_pok} {_bc_pok} max",
            BrightMot=_br_mot_total,
        )

    # --- v16.52 branch-identity diagnostics (diagnostic-only; nothing is added unless a diag consumer is enabled) ---
    # Reuses the already-built _br_cand/_bc_cand/_br_pok/_bc_pok sub-expressions: no new planes, resizers, blurs or PlaneStats.
    # Unavailable detector -> -1 (never 0/1). Legacy BrightCand/BrightPersistOK (and its fallback of 1) are left unchanged.
    _diag_consumer = bool(DiagExport or DiagHUD or TsukeDebug)
    if _diag_consumer:
        if det_bright is not None:
            _br_dbg_props.update(
                BrightNormCand=_br_cand,
                BrightCohCand=_bc_cand,
                BrightNormPersistOK=_br_pok,
                BrightCohPersistOK=_bc_pok,
                BrightDiagAvailable="1",
            )
        else:
            _br_dbg_props.update(
                BrightNormCand="0 1 -",
                BrightCohCand="0 1 -",
                BrightNormPersistOK="0 1 -",
                BrightCohPersistOK="0 1 -",
                BrightDiagAvailable="0",
            )

    det_raw = core.akarin.PropExpr(
        clips=_det_raw_clips,
        dict=lambda: dict(
            RawMot=(
                f"{_dg_raw_calc} dg! "
                f"{_weak_blur} "
                f"y.RMax {_nf_r_close} > x.BMax {CloseupBlurFloor:.6f} dg@ / > * + "
                f"{_hi_mot} + {_edge_mot} + {_cuv_mot} + {_br_mot_total} + 0 >"
            ),
            RawMotStrong=(
                f"{_dg_raw_calc} dg! "
                f"{_hi_mot} {_edge_mot} + {_cuv_mot} + {_br_mot_total} + 0 >"
            ),
            RMax="y.RMax",
            DarkGain=_dg_raw_calc,
            **_br_dbg_props,
        ),
    )
    raw_m1 = _shift_backward(det_raw, 1)
    raw_m2 = _shift_backward(det_raw, 2)
    raw_p1 = _shift_forward(det_raw, 1)
    raw_p2 = _shift_forward(det_raw, 2)

    det_prev_mot = core.akarin.PropExpr(
        clips=[raw_m1, raw_m2, det_raw],
        dict=lambda: dict(
            PrevRawMot="x.RawMot y.RawMot + 0 >",
            Prev1Mot="x.RawMot",
            CurRawMot="z.RawMot",
            CurRawMotStrong="z.RawMotStrong",
            CurRMax="z.RMax",
            CurDarkGain="z.DarkGain",
        ),
    )
    det_next_mot = core.akarin.PropExpr(
        clips=[raw_p1, raw_p2],
        dict=lambda: dict(
            NextRawMot="x.RawMot y.RawMot + 0 >",
        ),
    )

    _near_mot = "a.PrevRawMot b.NextRawMot + 0 >"
    _det_clips = [det_mean, det_blk, det_cov, det_prev_mot, det_next_mot, det_nf, det_cut]
    # x=det_mean, y=det_blk, z=det_cov, a=det_prev_mot, b=det_next_mot, c=det_nf, d=det_cut
    _nf_det_sym = "c"
    _cut_det_sym = "d"
    _not_cut = f"{_cut_det_sym}.NotCut"
    _dg_det = "a.CurDarkGain"
    _eff_act_b = (
        f"{ActiveStaticThresh:.6f} {_dg_det} / {CleanStaticThresh * 0.65:.6f} max {_nf_det_sym}.NoiseFloorB 1.25 * max {NoiseFloorMaxB:.6f} min"
        if AdaptiveNoiseFloor else f"{ActiveStaticThresh:.6f} {_dg_det} /"
    )
    if AdaptiveNoiseFloor and CleanSnrAdaptive:
        _clean_stat_b = f"{_nf_det_sym}.NoiseFloorB 0 > {_nf_det_sym}.NoiseFloorB {CleanSnrMult:.4f} * {CleanStaticThresh:.6f} max {StaticThresh:.6f} min {StaticThresh:.6f} ?"
        _eff_stat_b = f"{_clean_stat_b} {_dg_det} / {CleanStaticThresh * 0.65:.6f} max {_nf_det_sym}.NoiseFloorB 1.40 * max {NoiseFloorMaxB:.6f} min"
        _eff_move_b = _eff_stat_b
    elif AdaptiveNoiseFloor:
        _eff_stat_b = f"{StaticThresh:.6f} {_dg_det} / {CleanStaticThresh * 0.65:.6f} max {_nf_det_sym}.NoiseFloorB 1.40 * max {NoiseFloorMaxB:.6f} min"
        _eff_move_b = f"{MoveThresh:.6f} {_dg_det} / {CleanStaticThresh * 0.65:.6f} max {_nf_det_sym}.NoiseFloorB 1.40 * max {NoiseFloorMaxB:.6f} min"
    else:
        _eff_stat_b = f"{StaticThresh:.6f} {_dg_det} /"
        _eff_move_b = f"{MoveThresh:.6f} {_dg_det} /"

    _eff_static = f"{_near_mot} {_eff_act_b} {_eff_stat_b} ?"
    _eff_move = f"{_near_mot} {_eff_act_b} {_eff_move_b} ?"

    _pan_cov_expr = "z.PAverage"
    if det_cov_hi is not None:
        _ph_sym = _clip_syms[len(_det_clips)]
        _det_clips.append(det_cov_hi)
        _pan_cov_expr = f"{_nf_det_sym}.NoiseFloorB 0.003 - 0 max 0.005 / 1 min w! z.PAverage 1 w@ - * {_ph_sym}.PHAverage w@ * +"

    _step_limit = f"{_pan_cov_expr} {PanStepMinCov:.4f} >= {OrbitMaxStep:.6f} {DupMaxStep:.6f} ?"

    _lum_ratio = "x.LShift x.DDiff 0.004 max /"
    _is_fade = f"x.DDiff 0.008 >= {_lum_ratio} 0.75 >= * {_pan_cov_expr} 0.20 >= *" if FadeGuard else "0"
    _is_flash = f"x.DDiff 0.045 >= {_lum_ratio} 0.75 >= *" if FlashCopy else "0"
    _lock_dissolve = (
        f"x.DDiff {LockDissolveDiff:.6f} >= {_lum_ratio} {LockDissolveRatio:.4f} >= *"
        if LockDissolveBypass else "0"
    )
    _lock_boil = f"{_nf_det_sym}.NoiseFloorB {BoilLockThresh:.6f} >= 1 0 ?" if (AdaptiveNoiseFloor and LockBoilBypass) else "0"

    _lin_pt_expr = "0"
    if ExactDissolveMerge:
        _dm_sym = _clip_syms[len(_det_clips)]
        _dc_sym = _clip_syms[len(_det_clips) + 1]
        _det_clips.extend([det_lin_blk, det_lin_cov])
        _lin_pt_expr = (
            f"x.DDiff {DissolveMinDiff:.6f} >= "
            f"{_dm_sym}.DMAverage x.DDiff 0.004 max / {DissolveMeanRatio:.4f} <= * "
            f"{_dc_sym}.DCAverage {DissolveMaxCov:.4f} <= * "
            f"{_dm_sym}.DMMax {DissolveMaxPeak:.6f} <= * "
            f"{_not_cut} * 1 0 ?"
        )

    det = core.akarin.PropExpr(
        clips=_det_clips,
        dict=lambda: dict(
            IsDup=f"y.BMax {_eff_static} <= 1 a.CurRawMot - * 1 0 ?",
            IsMove=f"y.BMax {_eff_move} > a.CurRawMot + 0 > {_not_cut} * 1 0 ?",
            IsStep=f"y.BMax {_eff_static} > a.CurRawMot + 0 > x.DDiff {_step_limit} <= * {_not_cut} * 1 0 ?",
            IsOrbBig=f"y.BMax {_eff_static} > a.CurRawMot + 0 > x.DDiff {_step_limit} > * {_pan_cov_expr} {PanStepMinCov:.4f} >= * {_not_cut} * 1 0 ?",
            IsRun1s=f"y.BMax {_eff_static} > a.CurRawMot + 0 > {_not_cut} * x.DDiff {MainRunThresh:.6f} {_dg_det} / > * 1 0 ?",
            IsFast=f"y.BMax {_eff_static} > a.CurRawMot + 0 > {_not_cut} * x.DDiff {MainMotionThresh:.6f} {_dg_det} / > * 1 0 ?",
            PanRaw=f"y.BMax {_eff_static} > a.CurRawMot + 0 > {_not_cut} * {_pan_cov_expr} {PanMinCoverage:.4f} >= * x.DDiff {PanMinDiff:.6f} {_dg_det} / >= * 1 {_is_fade} - * 1 {_is_flash} - * 1 0 ?",
            IsFade=f"{_is_fade} {_is_flash} + 0 >",
            LockFade=f"{_lock_dissolve} 1 0 ?",
            LockBoil=_lock_boil,
            NoiseFloorB=f"{_nf_det_sym}.NoiseFloorB",
            DarkGain=_dg_det,
            LinPt=_lin_pt_expr,
            IsFlash=_is_flash,
            Prev1Mot="a.Prev1Mot",
            PanCov=_pan_cov_expr,
            DDiff="x.DDiff",
            BMax="y.BMax",
            RMax="a.CurRMax",
            RawMotStrong="a.CurRawMotStrong",
            NotCut=_not_cut,
        ),
    )


    tsuke_on = False
    if TsukePanCadence:
        try:
            _tmx = "y.DDiff z.DDiff max"
            _bmx = "y.BMax z.BMax max"
            _pmx = "y.PanCov z.PanCov max"
            _tp_global = f"x.DDiff {_tmx} {TsukePulseRatio:.4f} * > x.DDiff {_tmx} - {TsukePulseGap:.6f} >= *"
            _tp_cu = f"x.BMax {_bmx} 1.45 * > x.BMax {_bmx} - 0.012 >= * x.PanCov {CloseupCov:.4f} >= *"
            _tp_dist = f"x.BMax {_bmx} 1.80 * > x.BMax {_bmx} - 0.030 >= * x.PanCov 0.040 >= * x.PanCov {_pmx} 1.25 * >= *"
            _tp_base = (
                f"y.DDiff z.DDiff min {TsukeBaseMin:.6f} >= "
                f"y.DDiff z.DDiff max {max(float(TsukeBaseMin), 0.005):.6f} >= "
                f"y.DDiff z.DDiff min {float(TsukeBaseMin) * 0.5:.6f} >= * "
                f"y.PanCov z.PanCov max {min(float(CloseupCov), 0.10):.4f} >= * + 0 >"
            )
            _tp = (
                f"{_tp_global} {_tp_cu} + {_tp_dist} + 0 > "
                f"{_tp_base} * "
                f"x.DDiff {SceneChangeThresh:.6f} <= * x.NotCut *"
            )
            _tp_fast = "y.DDiff z.DDiff min 0.005500 >= y.PanCov z.PanCov min 0.120000 >= + 0 >"
            t1 = core.akarin.PropExpr(
                clips=[det, _shift_backward(det, 1), _shift_forward(det, 1)],
                dict=lambda: dict(TP=_tp, TD="x.DDiff", TPFast=_tp_fast),
            )
            _st = lambda u, v: f"{u} {v} - abs {TsukeSteady:.4f} {u} {v} max * <="
            _p3_l = f"c.TP {_st('y.TD', 'a.TD')} *"
            _p3_r = f"d.TP {_st('z.TD', 'b.TD')} *"
            _p3 = (
                "x.TP 1 y.TP - * 1 z.TP - * 1 a.TP - * 1 b.TP - * "
                f"{_p3_l} {_p3_r} + 0 > *"
            )
            _p2 = f"x.TP 1 y.TP - * 1 z.TP - * a.TP b.TP + 0 > * {_st('y.TD', 'z.TD')} *"
            t2 = core.akarin.PropExpr(
                clips=[t1, _shift_backward(t1, 1), _shift_forward(t1, 1), _shift_backward(t1, 2),
                       _shift_forward(t1, 2), _shift_backward(t1, 3), _shift_forward(t1, 3)],
                dict=lambda: dict(TP3=_p3, TP2=_p2, TPFast="x.TP x.TPFast *"),
            )
            _step3 = "x.TP3 x.TP c.TP3 d.TP3 + 0 > * + 0 >"
            _step2 = "x.TP2 x.TP a.TP2 b.TP2 + 0 > * + 0 >"
            _low3 = "1 x.TP - y.TP3 b.TP3 + a.TP3 + z.TP3 + 0 > *"
            _low2 = "1 x.TP - y.TP2 z.TP2 + 0 > *"
            t3 = core.akarin.PropExpr(
                clips=[t2, _shift_backward(t2, 1), _shift_forward(t2, 1), _shift_backward(t2, 2),
                       _shift_forward(t2, 2), _shift_backward(t2, 3), _shift_forward(t2, 3)],
                dict=lambda: dict(
                    MixStep=f"{_step3} {_step2} + 0 > 1 0 ?",
                    MixDup=f"{_low3} {_low2} + 0 > 1 0 ?",
                    TsukeMix=f"{_step3} {_step2} + {_low3} + {_low2} + 0 > 1 0 ?",
                    TsukeFast="x.TPFast y.TPFast + z.TPFast + a.TPFast + b.TPFast + 0 > 1 0 ?",
                ),
            )
            det = core.akarin.PropExpr(
                clips=[det, t3],
                dict=lambda: dict(
                    IsDup="x.IsDup y.MixDup + 0 > 1 y.MixStep - * 1 0 ?",
                    IsStep="y.MixDup 0 x.IsStep y.MixStep + 0 > ?",
                    TsukeMix="y.TsukeMix",
                    TsukeFast="y.TsukeFast",
                ),
            )
            tsuke_on = True
            _log(f"Tsuke-pan mixed-cadence detector active (mode={tsuke_mode}, PanCov>={CloseupCov:.2f} gated)")
        except Exception:
            _log("Tsuke-pan detector FAILED, continuing without it:\n" + traceback.format_exc())

    # --- v16.54 SlowPanWalkRescue (no clip/node below is built when False; validated on footage in v16.67, needs mpv buffered-frames >= 24) ---
    # v16.53's det_shift-based gate crashed live on Nagisa's pan (det_shift is built for dissolves, not for every moving frame). v16.54 does NOT touch det_shift.
    # Tracker: 9 candidate half-pel shifts (cx,cy) in {-1,0,1}^2 on a blurred 256x144 luma pair; residual E = mean(max(|next - base(p-c/2)| - floor, 0)).
    # Sub-step pan vector = parabola vertex over the marginal sums (1 step = 0.5*srcW/256 px = 3.75 px @1920), so a -2 px/frame pan reads ~-2 px (not 0 / -3.75).
    # Pan-compensated residual R = min over the 9 candidates. Evaluated lazily (Select) only where NotCut==1 and DDiff is inside the slow-motion band.
    # A character cel step is an isolated pulse of R (R >= ratio*max(neighbours), gap, <= ResidMax). Pulses at pairs n-1 and n+1 mark pair n as the held-cel pair;
    # adjacent pulses are impossible, so a 1s character (every pair changes) never triggers. Actuator = Tsuke-style IsDup/IsStep override -> existing R2 / HoldModel L=2.
    # Bridge (optional): the vector sum S = v[h]+v[h+1] is exported per frame (SWBr/SWBrX/SWBrY) for the static-lane pan alignment further below.
    _spw_on = False
    _spw_use4 = False
    _spw_bridge_on = False
    if SlowPanWalkRescue:
        try:
            if mode2 == "off":
                _log("SlowPanWalkRescue requested but Static2s='off'; fail closed, pipeline unchanged")
            else:
                _spw_n = int(src_clip.num_frames)
                _spw_hi = det_hi_unblur if (DetailRescue or EdgeDetailWeight) else core.resize.Bilinear(det_src, width=256, height=144, format=vs.GRAYS)
                _spw_b = core.std.BoxBlur(_spw_hi, hradius=1, vradius=1)
                _spw_nx = _shift_forward(_spw_b, 1)
                _spw_px_x = 0.5 * float(det_src.width) / 256.0
                _spw_px_y = 0.5 * float(det_src.height) / 144.0
                # <<SPW_EXPR_BEGIN>>
                def _spw_smp(cx_, cy_):
                    xs_ = [0] if cx_ == 0 else [0, -cx_]
                    ys_ = [0] if cy_ == 0 else [0, -cy_]
                    pts_ = [(a_, b_) for b_ in ys_ for a_ in xs_]
                    return " ".join("x" if p_ == (0, 0) else f"x[{p_[0]},{p_[1]}]" for p_ in pts_) + " +" * (len(pts_) - 1) + (f" {len(pts_)} /" if len(pts_) > 1 else "")

                _spw_cand_exprs = [
                    f"y {_spw_smp(cx_, cy_)} - abs {float(SlowPanWalkResidFloor):.6f} - 0 max"
                    for cy_ in (-1, 0, 1) for cx_ in (-1, 0, 1)
                ]

                def _spw_off(em_, e0_, ep_):
                    return (
                        f"{em_} vm! {e0_} vz! {ep_} vp! vm@ vz@ 2 * - vp@ + dn! "
                        f"dn@ 0.000001 > vm@ vp@ - 0.5 * dn@ / "
                        f"vm@ vp@ - abs 0.0005 < 0 vm@ vp@ < -2 2 ? ? ? -2 max 2 min"
                    )

                _spw_offx = _spw_off("x.SWE0 x.SWE3 + x.SWE6 +", "x.SWE1 x.SWE4 + x.SWE7 +", "x.SWE2 x.SWE5 + x.SWE8 +")
                _spw_offy = _spw_off("x.SWE0 x.SWE1 + x.SWE2 +", "x.SWE3 x.SWE4 + x.SWE5 +", "x.SWE6 x.SWE7 + x.SWE8 +")
                _spw_rmin = "x.SWE0 " + " ".join(f"x.SWE{i_} min" for i_ in range(1, 9))
                _spw_vx = f"{_spw_offx} {_spw_px_x:.6f} *"
                _spw_vy = f"{_spw_offy} {_spw_px_y:.6f} *"
                _spw_slow_e = f"{_spw_offx} abs {float(SlowPanWalkOffMax):.4f} <= {_spw_offy} abs {float(SlowPanWalkOffMax):.4f} <= *"
                _spw_fine_e = f"{_spw_offx} abs 1.0 <= {_spw_offy} abs 1.0 <= *"
                _spw_gate = f"x.NotCut 1 = x.DDiff {float(SlowPanWalkMinDiff):.6f} >= * x.DDiff {float(SlowPanWalkMaxDiff):.6f} <= * 1 0 ?"

                def _spw_pulse(c_, l_, r_):
                    return (
                        f"{l_}.SWR {r_}.SWR max mv! {c_}.SWR mv@ {float(SlowPanWalkPulseRatio):.4f} * >= "
                        f"{c_}.SWR mv@ - {float(SlowPanWalkPulseGap):.6f} >= * "
                        f"{c_}.SWR {float(SlowPanWalkResidMax):.6f} <= *"
                    )

                # x=det[n], y=S[n-2], z=S[n-1], a=S[n], b=S[n+1], c=S[n+2]
                _spw_hold = (
                    f"N 2 >= N 2 + {_spw_n} < * "
                    f"{_spw_pulse('z', 'y', 'a')} * {_spw_pulse('b', 'a', 'c')} * "
                    f"y.SWG * z.SWG * a.SWG * b.SWG * c.SWG * a.SWSlow * a.SWR {float(SlowPanWalkHoldMax):.6f} <= *"
                    + (" 1 x.TsukeMix - *" if tsuke_on else "")
                    + " 1 0 ?"
                )
                # diagnostic: why is SPWHold 0 here? bitmask of the hold conditions (127 == hold fires); behaviour of _spw_hold is unchanged
                _spw_why = " ".join([
                    f"N 2 >= N 2 + {_spw_n} < *",
                    _spw_pulse("z", "y", "a") + " 2 * +",
                    _spw_pulse("b", "a", "c") + " 4 * +",
                    "y.SWG z.SWG * a.SWG * b.SWG * c.SWG * 8 * +",
                    "a.SWSlow 16 * +",
                    f"a.SWR {float(SlowPanWalkHoldMax):.6f} <= 32 * +",
                    ("1 x.TsukeMix - 64 * +" if tsuke_on else "1 64 * +"),
                ])
                # 3s hold (A Q Q A): n = FIRST quiet pair, pulses at n-1 and n+2, both quiet pairs under HoldMax. x=det[n], y=S[n-2], z=S[n-1], a=S[n], b=S[n+1], c=S[n+2], d=S[n+3]
                _spw_maxlen = max(2, min(4, int(SlowPanWalkMaxLen)))  # v16.77: hard cap 4 (5s would need S[n+5] lookahead and a +-4 bridge window)
                if int(SlowPanWalkMaxLen) > 4:
                    _log(f"SlowPanWalkMaxLen={SlowPanWalkMaxLen} capped to 4")
                _spw_use4 = bool(_spw_maxlen >= 4 and _hold_max_len >= 4 and _hold_k_map.get(4, 0) > 0)
                if _spw_maxlen >= 4 and not _spw_use4:
                    _log(f"SlowPanWalkMaxLen=4 ignored: HoldMaxLen={_hold_max_len}, K(L=4)={_hold_k_map.get(4, 0)} (needs HoldMaxLen>=4 and Static3s != off)")
                _spw_tk = "1 x.TsukeMix -" if tsuke_on else "1"
                _spw_p3 = [
                    f"N 2 >= N 3 + {_spw_n} < *",
                    _spw_pulse("z", "y", "a"),
                    _spw_pulse("c", "b", "d"),
                    "y.SWG z.SWG * a.SWG * b.SWG * c.SWG * d.SWG *",
                    "a.SWSlow b.SWSlow *",
                    f"a.SWR {float(SlowPanWalkHoldMax):.6f} <= b.SWR {float(SlowPanWalkHoldMax):.6f} <= *",
                    _spw_tk,
                ]
                _spw_hold3 = (_spw_p3[0] + "".join(f" {p_} *" for p_ in _spw_p3[1:]) + " 1 0 ?") if (SlowPanWalk3s and _spw_maxlen >= 3) else "0"
                _spw_why3 = " ".join([_spw_p3[0]] + [f"{p_} {w_} * +" for p_, w_ in zip(_spw_p3[1:], (2, 4, 8, 16, 32, 64))])
                # v16.77 SlowPanWalkMaxLen>=4: holds of L>=4 frames are generated by loop (q=L-1 quiet pairs n..n+q-1, pulses at n-1 and n+q, n = FIRST quiet pair).
                # The 2s/3s tests above stay literal, so MaxLen<=3 builds the identical graph. H-stage clip letters: x=det[n], y=S[n-2], z=S[n-1], a=S[n], b=S[n+1], c=S[n+2], d=S[n+3], e=S[n+4], f=S[n-3]
                # (e/f exist only when _spw_use4; the letter budget is why the cap is 4).
                _spw_hold_by_len = {}
                if _spw_use4:
                    _lt4 = {-2: "y", -1: "z", 0: "a", 1: "b", 2: "c", 3: "d", 4: "e"}
                    _hm4 = f"{float(SlowPanWalkHoldMax):.6f}"
                    for _spw_L in range(4, _spw_maxlen + 1):
                        _q4 = _spw_L - 1
                        _p4 = [
                            f"N 2 >= N {_q4 + 1} + {_spw_n} < *",
                            _spw_pulse("z", "y", "a"),
                            _spw_pulse(_lt4[_q4], _lt4[_q4 - 1], _lt4[_q4 + 1]),
                            "y.SWG" + "".join(f" {_lt4[o_]}.SWG *" for o_ in range(-1, _q4 + 2)),
                            "a.SWSlow" + "".join(f" {_lt4[o_]}.SWSlow *" for o_ in range(1, _q4)),
                            f"a.SWR {_hm4} <=" + "".join(f" {_lt4[o_]}.SWR {_hm4} <= *" for o_ in range(1, _q4)),
                            _spw_tk,
                        ]
                        _spw_hold_by_len[_spw_L] = _p4[0] + "".join(f" {p_} *" for p_ in _p4[1:]) + " 1 0 ?"
                _spw_hold4 = _spw_hold_by_len.get(4, "0")
                _spw_h4_dict = dict(SPWHold4=_spw_hold4) if _spw_use4 else {}
                # final stage: x=det[n], y=H[n], z=H[n-1], a=H[n+1], b=H[n-2]. dup = 2s hold at n | 3s first quiet at n | 3s second quiet (first quiet at n-1); dup wins over step
                _spw_dupf = "y.SPWHold y.SPWHold3 + z.SPWHold3 +" + (" y.SPWHold4 + z.SPWHold4 + b.SPWHold4 +" if _spw_use4 else "") + " 0 >"
                _spw_stepf = "z.SPWHold a.SPWHold + a.SPWHold3 + b.SPWHold3 +" + (" a.SPWHold4 + c.SPWHold4 +" if _spw_use4 else "") + " 0 >"
                _spw_dup = f"{_spw_dupf} 1 {_spw_stepf} 0 x.IsDup ? ?"
                _spw_step = f"{_spw_dupf} 0 {_spw_stepf} 1 x.IsStep ? ?"
                _spw_code = "y.SPWHold 2 * y.SPWHold3 31 * + z.SPWHold3 32 * +" + (" y.SPWHold4 41 * + z.SPWHold4 42 * + b.SPWHold4 43 * +" if _spw_use4 else "")
                # bridge inputs. SWIn = this frame lies inside an SPW-detected 2s/3s hold (frames h,h+1 of a 2s hold; h,h+1,h+2 of a 3s hold). final stage: x=det[n], y=H[n], z=H[n-1], a=H[n+1], b=H[n-2]
                _spw_in = "y.SPWHold z.SPWHold + y.SPWHold3 + z.SPWHold3 + b.SPWHold3 +" + (" y.SPWHold4 + z.SPWHold4 + b.SPWHold4 + c.SPWHold4 +" if _spw_use4 else "") + " 0 >"
                # window of per-pair pan vector (src px/f) and fine flags at pairs n-2..n+2, taken from the S clips at the H stage (y=S[n-2], z=S[n-1], a=S[n], b=S[n+1], c=S[n+2])
                _spw_win = {}
                for _wk, _ws in zip(("m2", "m1", "0", "p1", "p2") + (("p3", "m3") if _spw_use4 else ()), "yzabc" + ("df" if _spw_use4 else "")):
                    _spw_win[f"SWX{_wk}"] = f"{_ws}.SWVx"
                    _spw_win[f"SWY{_wk}"] = f"{_ws}.SWVy"
                    _spw_win[f"SWF{_wk}"] = f"{_ws}.SWFine {_ws}.SWG *"
                # <<SPW_EXPR_END>>
                _spw_pc = [
                    core.std.PlaneStats(core.akarin.Expr(clips=[_spw_b, _spw_nx], expr=_spw_cand_exprs[_i]), prop=f"SWC{_i}")
                    for _i in range(9)
                ]
                _spw_e = core.akarin.PropExpr(
                    clips=[det] + _spw_pc,
                    dict=lambda: dict({f"SWE{_i}": f"{'yzabcdefg'[_i]}.SWC{_i}Average" for _i in range(9)}),
                )
                _spw_eval = core.akarin.PropExpr(
                    clips=[_spw_e],
                    dict=lambda: dict(SWG="1", SWR=_spw_rmin, SWVx=_spw_vx, SWVy=_spw_vy, SWSlow=_spw_slow_e, SWFine=_spw_fine_e),
                )
                _spw_fast = core.akarin.PropExpr(
                    clips=[det],
                    dict=lambda: dict(SWG="0", SWR="0.0", SWVx="0.0", SWVy="0.0", SWSlow="0", SWFine="0"),
                )
                _spw_s = core.akarin.Select(clip_src=[_spw_fast, _spw_eval], prop_src=[det], expr=_spw_gate)
                _spw_h = core.akarin.PropExpr(
                    clips=[
                        det, _shift_backward(_spw_s, 2), _shift_backward(_spw_s, 1),
                        _spw_s, _shift_forward(_spw_s, 1), _shift_forward(_spw_s, 2), _shift_forward(_spw_s, 3),
                        *([_shift_forward(_spw_s, 4), _shift_backward(_spw_s, 3)] if _spw_use4 else []),
                    ],
                    dict=lambda: dict(SPWHold=_spw_hold, SWVx="a.SWVx", SWVy="a.SWVy", SWFine="a.SWFine", SWR="a.SWR", SWSlow="a.SWSlow", SWG="a.SWG",
                                       SWWhy=_spw_why, SWRm2="y.SWR", SWRm1="z.SWR", SWRp1="b.SWR", SWRp2="c.SWR",
                                       SPWHold3=_spw_hold3, SWWhy3=_spw_why3, SWRp3="d.SWR", **_spw_win, **_spw_h4_dict),
                )
                _spw_bridge_on = bool(SlowPanWalkBridge)
                det = core.akarin.PropExpr(
                    clips=[det, _spw_h, _shift_backward(_spw_h, 1), _shift_forward(_spw_h, 1), _shift_backward(_spw_h, 2)] + ([_shift_backward(_spw_h, 3)] if _spw_use4 else []),
                    dict=lambda: dict(
                        IsDup=_spw_dup, IsStep=_spw_step, SlowPanWalk=_spw_code, SPWClaimed=f"{_spw_dupf} {_spw_stepf} + 0 >",
                        SWWhy3="y.SWWhy3", SWRp3="y.SWRp3",
                        SWR="y.SWR", SWVx="y.SWVx", SWVy="y.SWVy", SWSlow="y.SWSlow", SWG="y.SWG", SWFine="y.SWFine",
                        SWWhy="y.SWWhy", SWRm2="y.SWRm2", SWRm1="y.SWRm1", SWRp1="y.SWRp1", SWRp2="y.SWRp2",
                        **(dict(SWIn=_spw_in, **{k_: f"y.{k_}" for k_ in _spw_win}) if _spw_bridge_on else {}),
                    ),
                )
                _spw_on = True
                _log(
                    f"SlowPanWalkRescue active: tracker=9-tap@256x144 (1 step={_spw_px_x:.2f}px, det_shift NOT used) "
                    f"pulse ratio={SlowPanWalkPulseRatio:.2f} gap={SlowPanWalkPulseGap:.4f} resid<={SlowPanWalkResidMax:.3f} floor={SlowPanWalkResidFloor:.4f} "
                    f"slow |off|<={SlowPanWalkOffMax:.2f} DDiff pre-gate=[{SlowPanWalkMinDiff:.4f},{SlowPanWalkMaxDiff:.4f}] "
                    f"actuator=IsDup/IsStep override -> HoldModel bridge={_spw_bridge_on} maxLen={_spw_maxlen if _spw_use4 else (3 if (SlowPanWalk3s and _spw_maxlen >= 3) else 2)} srcFrames={_spw_n}"
                )
        except Exception:
            _spw_on = False
            _spw_bridge_on = False
            _log("SlowPanWalkRescue FAILED, continuing without it:\n" + traceback.format_exc())

    # --- DupNoiseDiscriminator (downstream of Tsuke + SlowPanWalk, before Smear): noise vs. real change on pairs NEITHER of them claimed ---
    # A pair the base logic called a change is a NOISE-DUPLICATE when, over a triple of frames, its blurred peak, the neighbouring pair's peak and the
    # skip-pair peak (KMax, n..n+2) are all comparable (lo >= 0.60*hi), small (hi <= NoiseDupMax) and the skip does not accumulate: peak k <= 1.35*max(pair peaks)
    # AND mean KAverage <= 1.45*max(pair mean DDiff, 0.002) (mean still catches frame-wide drift when a thin edge saturates the peak).
    # Forward triple (n,n+1,n+2): x.BMax, z.BMax, a.KMax/a.KAverage   backward triple (n-1,n,n+1): y.BMax, x.BMax, b.KMax/b.KAverage, gated N>0 (at frame 0 the shifted clips clamp to frame 0 itself). fwd OR bwd (a 3s hold has one broken side at each edge).
    # Vetoes: TsukeMix, SPWClaimed (SlowPanWalk dup OR step side), PanCov>=PanHysteresisCov, RawMotStrong (unblurred detail/edge/chroma/bright), cuts, fades.
    if DupNoiseDiscriminator and det_skip_blk is not None:
        def _nd_triple(p_, q_, k_, dp_, dq_, h_, l_):
            return (f"{p_} {q_} max {k_}.KMax max {h_}! {p_} {q_} min {k_}.KMax min {l_}! "
                    f"{h_}@ {NoiseDupMax:.6f} <= {l_}@ {h_}@ 0.60 * >= * {k_}.KMax {p_} {q_} max 1.35 * <= * "
                    f"{k_}.KAverage {dp_} {dq_} max 0.002000 max 1.4500 * <= *")
        _nd = (f"{_nd_triple('x.BMax', 'z.BMax', 'a', 'x.DDiff', 'z.DDiff', 'nh1', 'nl1')} "
               f"N 0 > {_nd_triple('y.BMax', 'x.BMax', 'b', 'y.DDiff', 'x.DDiff', 'nh2', 'nl2')} * + 0 > "
               f"1 x.IsDup - * x.NotCut * 1 x.RawMotStrong - * 1 x.IsFade - * x.PanCov {PanHysteresisCov:.4f} < *"
               + (" 1 x.TsukeMix - *" if tsuke_on else "") + (" 1 x.SPWClaimed - *" if _spw_on else ""))
        det = core.akarin.PropExpr(
            clips=[det, _shift_backward(det, 1), _shift_forward(det, 1), det_skip_blk, _shift_backward(det_skip_blk, 1)],
            dict=lambda: dict(
                NoiseDup=_nd,
                IsDup=f"{_nd} 1 x.IsDup ?",
                IsStep=f"{_nd} 0 x.IsStep ?",
                IsMove=f"{_nd} 0 x.IsMove ?",
                IsOrbBig=f"{_nd} 0 x.IsOrbBig ?",
                IsRun1s=f"{_nd} 0 x.IsRun1s ?",
                IsFast=f"{_nd} 0 x.IsFast ?",
                PanRaw=f"{_nd} 0 x.PanRaw ?",
            ),
        )
        _log(f"dup noise discriminator active (ceiling={NoiseDupMax}, tsuke-gated={tsuke_on}, spw-gated={_spw_on})")

    _hammer_active = False
    # True A->S->B Smear & Sub-Cut Impact Frame detector (default True): preserves isolated non-linear spikes as 24fps copies
    if _smear_on:
        try:
            _smear_expr = (
                f"N 1 > x.NotCut * y.NotCut * "
                f"b.KAverage {HardCutThresh:.6f} < * "
                f"x.BMax y.BMax min {SmearMinBMax:.6f} x.DarkGain / >= * "
                f"c.DMMax {SmearMinMidDev:.6f} x.DarkGain / >= * "
                f"x.BMax y.BMax min z.BMax a.BMax max {SmearIsoRatio:.4f} * >= * 1 0 ?"
            )
            det = core.akarin.PropExpr(
                clips=[
                    det,
                    _shift_backward(det, 1),
                    _shift_backward(det, 2),
                    _shift_forward(det, 1),
                    det_skip_c,
                    det_lin_blk,
                    det_new_cov,
                ],
                dict=lambda: dict(SmearFrame=_smear_expr, SmearMin="x.BMax y.BMax min", SmearOut="z.BMax a.BMax max", SmearDM="c.DMMax", SmearNC="d.SNAverage"),  # v16.77: SmearMin/SmearOut/SmearDM = the three smear-test inputs, exposed for the "subtle" HUD only
            )
            # --- Calibrated 256x144 high-res hammer smear rescue (thin fast swings/impacts below SmearMinBMax) ---
            # Alignment at source frame n (same as the SmearFrame join): x=det[n] (n->n+1 out), y=det[n-1] (n-1->n in),
            # z=det[n-2] (n-2->n-1 prev), a=det[n+1] (n+1->n+2 next); the 256x144 blk clips are shifted identically: b=[n], c=[n-1], d=[n-2], e=[n+1].
            if HammerSmearRescue:
                try:
                    _ham_srcs = []
                    if det_hi_blk is not None:
                        _ham_srcs.append(("H", det_hi_blk, "HMax", float(HammerMinHMax)))
                    if det_edge_blk is not None:
                        _ham_srcs.append(("E", det_edge_blk, "EMax", float(HammerMinEMax)))
                    if not _ham_srcs:
                        _log("HammerSmearRescue requested but neither det_hi_blk (DetailRescue) nor det_edge_blk (EdgeDetailWeight) exists; keeping the 128x72 smear detector only")
                    else:
                        _ham_chain = det
                        _ham_m1 = _shift_backward(det, 1)
                        _ham_m2 = _shift_backward(det, 2)
                        _ham_p1 = _shift_forward(det, 1)
                        for _hk, _hblk, _hprop, _hthr in _ham_srcs:
                            _h_str = f"b.{_hprop} x.DarkGain * c.{_hprop} y.DarkGain * min hst!"
                            _h_nbr = f"d.{_hprop} z.DarkGain * e.{_hprop} a.DarkGain * max hnb!"
                            _h_expr = f"{_h_str} {_h_nbr} hst@ {_hthr:.6f} >= hst@ hnb@ {float(HammerIsoRatio):.4f} * >= * 1 0 ?"
                            _ham_chain = core.akarin.PropExpr(
                                clips=[
                                    _ham_chain, _ham_m1, _ham_m2, _ham_p1,
                                    _hblk, _shift_backward(_hblk, 1), _shift_backward(_hblk, 2), _shift_forward(_hblk, 1),
                                ],
                                dict=lambda _k=_hk, _e=_h_expr: {f"Hammer{_k}Cand": _e},
                            )
                        _ham_src_n = int(src_clip.num_frames)
                        _ham_cand = " ".join(f"x.Hammer{_hk}Cand" for _hk, _, _, _ in _ham_srcs) + (" +" * (len(_ham_srcs) - 1)) + " 0 >"
                        _ham_b_floor = f"x.BMax y.BMax min {float(HammerMinBMax):.6f} x.NoiseFloorB 4.0 * max >="
                        _ham_no_pan = "1 x.PanRaw y.PanRaw * -"
                        _ham_b_iso = "x.BMax y.BMax min a.BMax b.BMax max 1.25 * >= x.BMax y.BMax min x.BMax y.BMax max 0.30 * >= *"
                        _ham_expr = (
                            f"N 1 > N 2 + {_ham_src_n} < * x.NotCut * y.NotCut * "
                            f"z.KAverage {HardCutThresh:.6f} < * {_ham_b_floor} * {_ham_no_pan} * {_ham_b_iso} * {_ham_cand} * 1 0 ?"
                        )
                        det = core.akarin.PropExpr(
                            clips=[_ham_chain, _ham_m1, det_skip_c, _ham_m2, _ham_p1],
                            dict=lambda: dict(
                                HammerSmear=_ham_expr,
                                SmearFrame=f"x.SmearFrame {_ham_expr} + 0 >",
                            ),
                        )
                        _hammer_active = True
                        _log(
                            f"HammerSmearRescue active (calibrated): branches={[k_ for k_, _, _, _ in _ham_srcs]} "
                            f"minHMax={HammerMinHMax:.3f} minEMax={HammerMinEMax:.3f} isoRatio={HammerIsoRatio:.2f} minBMax={HammerMinBMax:.3f} srcFrames={_ham_src_n}"
                        )
                except Exception:
                    _log("HammerSmearRescue FAILED, keeping the v16.51 smear detector:\n" + traceback.format_exc())
            if SmearRecurVeto:
                # SmearRaw = candidate before the veto (base OR hammer). SmearFrame is cleared when SmearRaw also fired 3 source frames earlier (repeating cadence, not an isolated smear).
                det = core.akarin.PropExpr(clips=[det], dict=lambda: dict(SmearRaw="x.SmearFrame"))
                det = core.akarin.PropExpr(
                    clips=[det, _shift_backward(det, 3)],
                    dict=lambda: dict(SmearFrame="x.SmearRaw 1 y.SmearRaw - *", SmearRecur="x.SmearRaw y.SmearRaw *"),
                )
                _log("SmearRecurVeto active: smear candidates that also fired 3 source frames earlier are treated as cadence (no copy)")
            det = core.akarin.PropExpr(
                clips=[det, _shift_forward(det, 1)],
                dict=lambda: dict(
                    SmearCopy="x.SmearFrame y.SmearFrame + 0 >",
                    IsStep="x.IsStep 1 x.SmearFrame y.SmearFrame + 0 > - *",
                    IsDup=("x.IsDup" if SmearKeepDup else "x.IsDup 1 x.SmearFrame y.SmearFrame + 0 > - *"),
                ),
            )
            _log(f"smear/impact copy active (minBMax={SmearMinBMax:.3f}, minMidDev={SmearMinMidDev:.3f}, isoRatio={SmearIsoRatio:.1f}x)")
        except Exception:
            _smear_on = False
            _log("smear/impact detector FAILED, continuing without it:\n" + traceback.format_exc())
    elif HammerSmearRescue:
        _log("HammerSmearRescue requested but SmearCopy=False: rescue cannot be applied (fail closed, pipeline unchanged)")

    if Layered3sBridge:
        try:
            _l3_smear = "z.SmearNC 0.006000 <= 1 x.SmearCopy - * 1 z.SmearCopy - *" if _smear_on else "1"
            _l3_hit = (
                f"N 0 > y.IsDup * x.IsStep * z.IsStep * a.IsDup * "
                f"x.NotCut * z.NotCut * "
                f"1 x.PanRaw - * 1 z.PanRaw - * "
                f"x.PanCov 0.250000 < * z.PanCov 0.250000 < * "
                f"x.DDiff 0.080000 <= * z.DDiff 0.080000 <= * "
                f"{_l3_smear} * 1 0 ?"
            )
            det = core.akarin.PropExpr(
                clips=[det, _shift_backward(det, 1), _shift_forward(det, 1), _shift_forward(det, 2)],
                dict=lambda: dict(
                    Layered3s=_l3_hit,
                    IsDup=f"{_l3_hit} 1 x.IsDup ?",
                    IsStep=f"{_l3_hit} 0 x.IsStep ?",
                ),
            )
            _log("Layered3sBridge active: bridges (Dup, Step, Step, Dup) mosaic walks across S0->S3")
        except Exception:
            _log("Layered3sBridge FAILED, continuing without it:\n" + traceback.format_exc())

    # Optional Pop-frame (A->B->A) detector (default False): hardened against frame-0 clamp, 1s shake, and 2s/3s pre-pop ghosting
    if _pop_on:
        try:
            _pop_expr = (
                f"N 0 > x.BMax y.BMax min {PopMinBMax:.6f} >= * "
                f"z.KMax x.BMax y.BMax min {PopReturnRatio:.4f} * <= * 1 0 ?"
            )
            det = core.akarin.PropExpr(
                clips=[det, _shift_backward(det, 1), det_skip_c],
                dict=lambda: dict(PopRaw=_pop_expr),
            )
            det = core.akarin.PropExpr(
                clips=[det, _shift_backward(det, 1), _shift_forward(det, 1)],
                dict=lambda: dict(PopFrame="x.PopRaw 1 y.PopRaw - * 1 z.PopRaw - *"),
            )
            det = core.akarin.PropExpr(
                clips=[det, _shift_forward(det, 1)],
                dict=lambda: dict(
                    PopCopy="x.PopFrame y.PopFrame + 0 >",
                    IsStep="x.IsStep 1 x.PopFrame y.PopFrame + 0 > - *",
                    IsDup="x.IsDup 1 x.PopFrame y.PopFrame + 0 > - *",
                ),
            )
            _log(f"pop-frame copy active (isolated, min BMax {PopMinBMax:.3f}, return ratio {PopReturnRatio:.2f})")
        except Exception:
            _pop_on = False
            _log("pop-frame detector FAILED, continuing without it:\n" + traceback.format_exc())

    # Dual-verified linear dissolve gate (requires collinearity across n-1..n+1 AND n..n+2, non-cut, non-dup)
    det = core.akarin.PropExpr(
        clips=[det, _shift_backward(det, 1), _shift_forward(det, 1)],
        dict=lambda: dict(
            ExactDissolve=(
                "N 0 > x.NotCut * 1 x.IsDup - * 1 y.IsDup - * x.LinPt * z.LinPt * 1 0 ?"
                if ExactDissolveMerge else "0"
            ),
            IsChg="1 x.IsDup -",
            # IsStepEff = IsStep OR gapStep. RPN reads: <gapStep product> x.IsStep + 0 >  (IsStep is an ADDEND, not a filter).
            # gapStep = NotCut & !IsOrbBig & DDiff<SceneChangeThresh & !IsDup & !SmearCopy & !PopCopy. With the raw detectors, IsDup=0 & IsStep=0 & NotCut=1 & !IsOrbBig
            # can only mean DDiff in (step_limit, SceneChangeThresh) with PanCov<PanStepMinCov, i.e. exactly the classification gap.
            IsStepEff=(
                f"x.NotCut 1 x.IsOrbBig - * x.DDiff {SceneChangeThresh:.6f} < * 1 x.IsDup - *"
                + (" 1 x.SmearCopy - *" if _smear_on else "") + (" 1 x.PopCopy - *" if _pop_on else "") + " x.IsStep + 0 >"
                if StepGapAsStep else "x.IsStep"
            ),
        ),
    )

    # --- v16.51 DiagExport (default OFF for live mpv; chunked <=8 clips per PropExpr when enabled) ---
    if DiagExport:
        try:
            _ex = [
                (det_raw, {
                    "RawMot": "RawMot",
                    "BRMax": "BRMax", "BEMax": "BEMax", "BC1Max": "BC1Max", "BC1Average": "BC1Average",
                    "BC2FwdMax": "BC2FwdMax", "BC2PrvMax": "BC2PrvMax",
                    "BrightCand": "BrightCand", "BrightPersistOK": "BrightPersistOK", "BrightMot": "BrightMot",
                    "BrightNormCand": "BrightNormCand", "BrightCohCand": "BrightCohCand",
                    "BrightNormPersistOK": "BrightNormPersistOK", "BrightCohPersistOK": "BrightCohPersistOK",
                    "BrightDiagAvailable": "BrightDiagAvailable",
                }),
                (det_nf, {"NoiseFloorR": "NoiseFloorR"}),
                (det_lin_blk, {"DMAverage": "DMAverage", "DMMax": "DMMax"}),
                (det_lin_cov, {"DCAverage": "DCAverage"}),
                (det_skip_blk, {"KMax_n": "KMax", "KAvg_n": "KAverage"}),
                (det_skip_c, {"KMax_c": "KMax", "KAvg_c": "KAverage"}),
                (det_hi_blk, {"HMax": "HMax"}),
                (det_edge_blk, {"EMax": "EMax"}),
                (det_uv_blk, {"CUVMax": "CUVMax"}),
                (det_shift, {"PanShiftDrop": "PanShiftDrop", "PanShiftCov0": "PanShiftCov0", "PanShiftBest": "PanShiftBest"}),
            ]
            if tsuke_on:
                _ex.append((t3, {k: k for k in ("TP", "TP2", "TP3", "MixStep", "MixDup")}))
            _ex = [(c_, m_) for c_, m_ in _ex if c_ is not None]
            _ex_total = sum(len(m_) for _, m_ in _ex)
            for _eb in range(0, len(_ex), 7):
                _ex_chunk = _ex[_eb:_eb + 7]
                _exd = {o_: f"{_clip_syms[i_]}.{s_}" for i_, (_, m_) in enumerate(_ex_chunk, 1) for o_, s_ in m_.items()}
                if _exd:
                    det = core.akarin.PropExpr(clips=[det] + [c_ for c_, _ in _ex_chunk], dict=lambda _ed=_exd: _ed)
            _log(f"diag export active ({_ex_total} props from {len(_ex)} side clips)")
        except Exception:
            _log("diag export FAILED, continuing without it:\n" + traceback.format_exc())
    elif PanShiftAlways and det_shift is not None:
        det = core.akarin.PropExpr(
            clips=[det, det_shift],
            dict=lambda: dict(PanShiftDrop="y.PanShiftDrop", PanShiftCov0="y.PanShiftCov0"),
        )

    static_active = (mode2 != "off" or mode3 != "off")
    _main_dwell_eff = bool(MainDwell and static_active and not _use_neo_static)

    _audit_notes = _audit_config(
        _raw_use_neo, NeoRIFELanes, _neo_onnx_path, _has_vs_inf, (_use_neo_main or _use_neo_static), _use_neo_main, _use_neo_static, NeoRIFEInvertT,
        ModelID, stat_wh, _stat_align, _gov3_on, mode2, mode3,
        PlainPan3Mode, Budget2sGuard, tsuke_on, _raw_limb_restrain, _eff_limb_restrain, NeoRIFEAutoUniformT,
        Bridge4s, StrictCadenceOnly, SkipStaticRife, AntiPingPong1s,
        PanRouteToStatic, _main_cuda_graph, StaticCudaGraph,
        StaticLockMode, BlurSpikeMinCov, DiagHUD, AdaptiveGov, ShotProfiles,
        hold_mode=HoldModelMode, hold_max_len=_hold_max_len, hold_k_map=_hold_k_map, exact_dissolve=ExactDissolveMerge,
        force_gov3=Force3sGovernor, duty_3s=_duty_3s, pan_cap=_pan_cap, std_duty=GovStdDuty,
        main_dwell=_main_dwell_eff, raw_main_dwell=MainDwell, hammer_smear=_hammer_active,
        adaptive_noise=AdaptiveNoiseFloor, lock_boil_bypass=LockBoilBypass, smear_copy=_smear_on,
        clean_snr=CleanSnrAdaptive, dark_norm=DarkNormAdaptive, edge_detail=EdgeDetailWeight, chroma_diff=(det_uv_blk is not None),
        pan_guard=ExactDissolvePanGuard, pan_evidence_mode=PanEvidenceMode, pan_shift_probe=(det_shift is not None),
        lock_unlock_on_pan=LockUnlockOnPan, bright_norm=BrightNormAdaptive, bright_coh=BrightCoherentRescue,
        bright_persist=BrightPersistGuard, diag_export=DiagExport,
    )
    for _n in _audit_notes:
        _log(f"AUDIT {_n}")
    if not _audit_notes:
        _log("AUDIT OK: 0 knob conflicts or redundant settings detected")

    det_m1 = _shift_backward(det, 1)
    det_m2 = _shift_backward(det, 2)
    det_m3 = _shift_backward(det, 3)
    det_m4 = _shift_backward(det, 4)
    det_p1 = _shift_forward(det, 1)
    det_p2 = _shift_forward(det, 2)

    # ±5 frame Hold-Length (p, L) window (computed cleanly in Zero-GIL akarin.PropExpr)
    det_m5 = _shift_backward(det, 5)
    det_p3 = _shift_forward(det, 3)
    det_p4 = _shift_forward(det, 4)
    _hold_p_expr = (
        "N 0 = 1 y.IsChg ? 0 "
        "N 2 < 1 z.IsChg ? 1 "
        "N 3 < 1 a.IsChg ? 2 "
        "N 4 < 1 b.IsChg ? 3 "
        "N 5 < 1 c.IsChg ? 4 5 ? ? ? ? ?"
    )
    det = core.akarin.PropExpr(
        clips=[det, det_m1, det_m2, det_m3, det_m4, det_m5],
        dict=lambda: dict(HoldP=_hold_p_expr),
    )
    _hold_q_expr = "x.IsChg 0 y.IsChg 1 z.IsChg 2 a.IsChg 3 b.IsChg 4 5 ? ? ? ? ?"
    _sm_es = (lambda s: f" 1 {s}.SmearCopy - *") if _smear_on else (lambda s: "")
    _pp_es = (lambda s: f" 1 {s}.PopCopy - *") if _pop_on else (lambda s: "")
    _es = lambda s: f"{s}.IsStep {s}.NotCut 1 {s}.IsOrbBig - * {s}.DDiff {SceneChangeThresh:.6f} < *{_sm_es(s)}{_pp_es(s)} + 0 >"
    _end_step_expr = f"x.IsChg {_es('x')} y.IsChg {_es('y')} z.IsChg {_es('z')} a.IsChg {_es('a')} b.IsChg {_es('b')} 0 ? ? ? ? ?"
    det = core.akarin.PropExpr(
        clips=[det, det_p1, det_p2, det_p3, det_p4],
        dict=lambda: dict(
            HoldQ=_hold_q_expr,
            EndIsStep=_end_step_expr,
        ),
    )
    det = core.akarin.PropExpr(
        clips=[det],
        dict=lambda: dict(
            HoldL=f"x.HoldP x.HoldQ + 1 + {_hold_max_len + 1} min",
            HoldValid=f"x.HoldP x.HoldQ + 1 + {_hold_max_len} <= x.EndIsStep *",
        ),
    )
    # Re-bind shifted det clips so meta_1x sees HoldP/Q/L/Valid on x, y, z, ...
    det_m1 = _shift_backward(det, 1)
    det_m2 = _shift_backward(det, 2)
    det_m3 = _shift_backward(det, 3)
    det_m4 = _shift_backward(det, 4)
    det_p1 = _shift_forward(det, 1)
    det_p2 = _shift_forward(det, 2)

    r3_on = "0" if mode3 == "off" else "1"
    r2_on = "0" if mode2 == "off" else "1"

    s3_0 = "1 y.IsDup - *" if StrictCadenceOnly else ""
    s3_1 = "1 z.IsDup - *" if StrictCadenceOnly else ""
    s3_2 = "1 c.IsDup - *" if StrictCadenceOnly else ""
    oc_on = "1" if OrbitStepCadence else "0"
    _r3_0_base = f"{r3_on} {s3_0} x.IsDup * a.IsDup * b.IsStepEff *".strip()
    _r3_1_base = f"{r3_on} N 0 > * {s3_1} y.IsDup * x.IsDup * a.IsStepEff *".strip()
    _r3_2_base = f"{r3_on} N 1 > * {s3_2} z.IsDup * y.IsDup * x.IsStepEff *".strip()
    if Bridge4s and StrictCadenceOnly:
        _r3_0_expr = f"{_r3_0_base} {r3_on} N 1 > * 1 z.IsDup - * y.IsDup * x.IsDup * a.IsDup * b.IsStepEff * + 0 >"
        _r3_1_expr = f"{_r3_1_base} {r3_on} N 2 > * 1 c.IsDup - * z.IsDup * y.IsDup * x.IsDup * a.IsStepEff * + 0 >"
        _r3_2_expr = f"{_r3_2_base} {r3_on} N 3 > * 1 d.IsDup - * c.IsDup * z.IsDup * y.IsDup * x.IsStepEff * + 0 >"
    else:
        _r3_0_expr = _r3_0_base
        _r3_1_expr = _r3_1_base
        _r3_2_expr = _r3_2_base

    # CadenceConf (0.0..1.0): plateau stability + step-to-plateau SNR + gated grid periodicity
    _plat_score = f"1 x.BMax a.BMax max {StaticThresh * 1.5:.6f} / - 0 max 1 min"
    _plat_dd = "x.DDiff a.DDiff max"
    _snr_score = f"b.NotCut 1 {_plat_dd} b.DDiff 0.008 max / 2.5 * - 0 max 1 min *"
    _on_grid = "y.NotCut y.IsStep * 0 >"
    _grid_score = f"{_on_grid} 1 b.DDiff y.DDiff - abs b.DDiff y.DDiff max 0.012 max / 0.45 * - 0 max 1 min 0.90 ?"
    _cad_conf_expr = f"{_plat_score} 0.45 * {_snr_score} 0.55 * + {_grid_score} * 0 max 1 min"
    _step_jit = "b.DDiff y.DDiff - abs b.DDiff y.DDiff max 0.012 max /"
    _cel_rmax = "x.RMax y.RMax max a.RMax max b.RMax max"
    _fx_step_expr = (
        f"{_on_grid} b.DDiff 0.020 > * {_cel_rmax} 0.040 >= * "
        f"{_step_jit} 0.35 > * x.PanCov 0.45 < *" + (" 1 x.TsukeMix - *" if tsuke_on else "")
    )

    meta_1x = core.akarin.PropExpr(
        clips=[det, det_m1, det_m2, det_p1, det_p2, det_m3, det_m4],
        dict=lambda: dict(
            R3_0=_r3_0_expr,
            R3_1=_r3_1_expr,
            R3_2=_r3_2_expr,
            CadenceConf=_cad_conf_expr,
            FXStepSig=_fx_step_expr,
            PlatRMax="x.RMax a.RMax max",
            Pan3=(
                f"b.PanCov {PanMinCoverage:.4f} >= b.DDiff {PanMinDiff:.6f} b.DarkGain / >= * "
                f"b.PanCov {CloseupCov:.4f} >= b.DDiff {CloseupDiff:.6f} b.DarkGain / >= * + "
                f"b.BMax 0.045000 b.DarkGain / >= b.PanCov {CloseupCov:.4f} >= * + 0 > "
                f"1 x.IsFade - * 1 b.IsFade - *"
            ),
            TsukeHold=("x.TsukeMix x.NotCut * 1 x.IsFade - *" if tsuke_on else "0"),
            TsukeFast=("x.TsukeFast" if tsuke_on else "0"),
            IsPanHold=(
                f"x.PanRaw y.PanRaw a.PanRaw + 0 > x.NotCut * x.PanCov {PanHysteresisCov:.4f} >= * x.DDiff {PanMinDiff:.6f} >= * +"
                + ((" x.TsukeMix x.NotCut * +" if PanHoldTsukeLocal else " x.TsukeMix y.TsukeMix z.TsukeMix a.TsukeMix b.TsukeMix + + + + 0 > x.NotCut * +") if tsuke_on else "")
                + " 0 > 1 x.IsFade - *"
            ),
            IsFlash="x.IsFlash",
            B2_1=f"{oc_on} N 0 > * {s3_1} y.IsDup * x.IsOrbBig *" + (" 1 y.TsukeMix - * 1 x.TsukeMix - *" if tsuke_on else ""),
            B3_1=f"{oc_on} N 0 > * {s3_1} y.IsDup * x.IsDup * a.IsOrbBig *" + (" 1 y.TsukeMix - * 1 x.TsukeMix - * 1 a.TsukeMix - *" if tsuke_on else ""),
            B3_2=f"{oc_on} N 1 > * {s3_2} z.IsDup * y.IsDup * x.IsOrbBig *" + (" 1 z.TsukeMix - * 1 y.TsukeMix - * 1 x.TsukeMix - *" if tsuke_on else ""),
            TsukeMix=("x.TsukeMix" if tsuke_on else "0"),
            RMax="x.RMax",
            NotCut="x.NotCut",
            LockBoil="x.LockBoil",
            NoiseFloorB="x.NoiseFloorB",
            DarkGain="x.DarkGain",
        ),
    )

    s2_0 = "1 y.IsDup - *" if StrictCadenceOnly else ""
    s2_1 = "1 a.IsDup - *" if StrictCadenceOnly else ""
    _raw_main1s = "y.IsRun1s x.IsRun1s * x.IsRun1s z.IsRun1s * + y.IsFast z.IsFast * x.IsMove * + x.IsFast + 0 >"
    _use_main1s_expr = f"x.IsPanHold 0 {_raw_main1s} ?" if PanRouteToStatic else _raw_main1s

    if ShotProfiles:
        _fx_sig = "x.FXStepSig"
        _pan_sig = "x.IsPanHold x.PanCov 0.22 >= x.DDiff 0.010 >= * y.DDiff z.DDiff min 0.004 >= * + 0 >"
        _hold_cut_sig = "1 x.NotCut - x.IsDup y.IsDup * z.IsDup * + 0 >"
        _std3_sig = "x.IsMove x.R3_0 + x.R3_1 + x.R3_2 + 0 >"
        _shot_id_expr = (
            f"{_hold_cut_sig} 0 "
            f"{_pan_sig} 2 "
            f"{_fx_sig} 4 "
            f"{_use_main1s_expr} 3 "
            f"{_std3_sig} 1 0 ? ? ? ? ?"
        )
    else:
        _shot_id_expr = "0"

    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, det_m1, det_p1, det_m2],
        dict=lambda: dict(
            R2_0=f"{r2_on} x.R3_0 x.R3_1 + x.R3_2 + 0 = * {s2_0} x.IsDup * z.IsStepEff *".strip(),
            R2_1=f"{r2_on} x.R3_0 x.R3_1 + x.R3_2 + 0 = * N 0 > * {s2_1} y.IsDup * x.IsStepEff *".strip(),
            UseMain1s=_use_main1s_expr,
            ShotID=_shot_id_expr,
            PopCopy=("x.PopCopy" if _pop_on else "0"),
            SmearCopy=("x.SmearCopy" if _smear_on else "0"),
            Pan3Hold="x.R3_0 x.Pan3 * x.NotCut *",
        ),
    )

    _meta_pan_base = meta_1x

    # Pass 2b: Temporal Confidence Memory across adjacent 3s cel holds
    _m1_1x = _shift_backward(meta_1x, 1)
    _m2_1x = _shift_backward(meta_1x, 2)
    _m3_1x = _shift_backward(meta_1x, 3)
    _m4_1x = _shift_backward(meta_1x, 4)

    _cut_clear3 = "x.NotCut y.NotCut * z.NotCut * a.NotCut *"
    _cut_clear4 = f"{_cut_clear3} b.NotCut *"
    _use_a3 = f"{_cut_clear3} a.R3_0 *"
    _use_b4 = f"{_cut_clear4} 1 a.R3_0 - * b.R3_0 *"
    _has_prev3 = f"{_use_a3} {_use_b4} + 0 >"
    _prev3_conf = f"{_use_a3} a.CadenceConf b.CadenceConf ?"
    _conf_mem_expr = f"{_has_prev3} x.CadenceConf 0.65 * {_prev3_conf} 0.35 * + x.CadenceConf ?" if AdaptiveGov else "x.CadenceConf"
    _conf_bad = f"x.CadenceConf {ConfF5Min:.4f} <" if AdaptiveGov else "0"
    _acting_bad = f"x.ShotID 1 = x.PlatRMax {CloseupRawThresh:.6f} > * x.CadenceConf {ConfF5ActingMin:.4f} < *" if (ShotProfiles and AdaptiveGov) else "0"
    _raw_bad_expr = f"{_conf_bad} {_acting_bad} + 0 >" if mode3 == "F5" else "0"

    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, _m1_1x, _m2_1x, _m3_1x, _m4_1x],
        dict=lambda: dict(
            ConfMem=_conf_mem_expr,
            RawBadR4=_raw_bad_expr,
        ),
    )

    _pan_seq_needed = bool((mode3 == "F5" and _gov3_on and PlainPan3Mode not in ("full", "steady") and _duty_3s > 0) or DiagExport or TsukeDebug)
    if _pan_seq_needed and _pan_seq_long:
        # Phase-consistent 3s pan hold counter (0..359 holds / 1,080 source frames / ~45s) for seekable offline files
        # Stage 1: 5-hold streak (0 = inactive, 1..4 = exact length, 5 = >=5 holds / 15f)
        _pan_seq_clip = core.akarin.PropExpr(
            clips=[
                _meta_pan_base,
                _shift_backward(_meta_pan_base, 3),
                _shift_backward(_meta_pan_base, 6),
                _shift_backward(_meta_pan_base, 9),
                _shift_backward(_meta_pan_base, 12),
            ],
            dict=lambda: dict(
                PanStreak5=(
                    "x.Pan3Hold 0 = 0 "
                    "N 3 >= y.Pan3Hold * 0 = 1 "
                    "N 6 >= z.Pan3Hold * 0 = 2 "
                    "N 9 >= a.Pan3Hold * 0 = 3 "
                    "N 12 >= b.Pan3Hold * 0 = 4 5 ? ? ? ? ?"
                )
            ),
        )
        # Stage 2: 30-hold streak (0 = inactive, 1..29 = exact length, 30 = >=30 holds / 90f)
        _pan30_clips = [
            ("y", 15, 5), ("z", 30, 10), ("a", 45, 15), ("b", 60, 20), ("c", 75, 25),
        ]
        _pan30_parts = ["x.PanStreak5 0 = 0", "x.PanStreak5 5 < x.PanStreak5"]
        for _v, _sh, _base in _pan30_clips[:-1]:
            _pan30_parts.append(f"N {_sh} >= {_v}.PanStreak5 5 = * 0 = {_base} N {_sh} >= {_v}.PanStreak5 * +")
        _v, _sh, _base = _pan30_clips[-1]
        _pan30_parts.append(f"{_base} N {_sh} >= {_v}.PanStreak5 * +")
        _pan30_expr = " ".join(_pan30_parts) + " " + " ".join(["?"] * (1 + len(_pan30_clips)))
        _pan_seq_clip = core.akarin.PropExpr(
            clips=[_pan_seq_clip] + [_shift_backward(_pan_seq_clip, _sh) for _, _sh, _ in _pan30_clips],
            dict=lambda: dict(PanStreak30=_pan30_expr),
        )
        # Stage 3: 360-hold (1,080 source frames / ~45s) phase-consistent pan hold index (0..359)
        _pan360_vars = ["y", "z", "a", "b", "c", "d", "e", "f", "g", "h", "i"]
        _pan360_clips = [(_v, 90 * (_idx + 1), 29 + 30 * _idx) for _idx, _v in enumerate(_pan360_vars)]
        _panseq_parts = ["x.PanStreak30 0 = 0", "x.PanStreak30 30 < x.PanStreak30 1 -"]
        for _v, _sh, _base in _pan360_clips[:-1]:
            _panseq_parts.append(f"N {_sh} >= {_v}.PanStreak30 30 = * 0 = {_base} N {_sh} >= {_v}.PanStreak30 * +")
        _v, _sh, _base = _pan360_clips[-1]
        _panseq_parts.append(f"{_base} N {_sh} >= {_v}.PanStreak30 * +")
        _panseq_expr = " ".join(_panseq_parts) + " " + " ".join(["?"] * (1 + len(_pan360_clips)))
        _pan_seq_clip = core.akarin.PropExpr(
            clips=[_pan_seq_clip] + [_shift_backward(_pan_seq_clip, _sh) for _, _sh, _ in _pan360_clips],
            dict=lambda: dict(PanHoldSeq=_panseq_expr),
        )
    elif _pan_seq_needed:
        # mpv-safe bounded lookback (max 6 source frames): onset-locked holds 0..1, then continuous N/3 duty
        _pan_seq_clip = core.akarin.PropExpr(
            clips=[_meta_pan_base, _shift_backward(_meta_pan_base, 3), _shift_backward(_meta_pan_base, 6)],
            dict=lambda: dict(
                PanHoldSeq=(
                    "x.Pan3Hold 0 = 0 "
                    "N 3 >= y.Pan3Hold * 0 = 0 "
                    "N 6 >= z.Pan3Hold * 0 = 1 "
                    "N 3 / floor ? ? ?"
                )
            ),
        )
    else:
        _pan_seq_clip = None

    # Pass 3: Hysteresis-stabilized Q3R / Q3S + ForcedR4Why
    _m1_1x = _shift_backward(meta_1x, 1)
    _m2_1x = _shift_backward(meta_1x, 2)
    _m3_1x = _shift_backward(meta_1x, 3)
    _m4_1x = _shift_backward(meta_1x, 4)
    _no_recent_2s = "y.R2_0 y.R2_1 + z.R2_0 + z.R2_1 + 0 ="

    _a_was_bad = f"a.RawBadR4 a.ConfMem {ConfF5ExitMin:.4f} < + 0 >"
    _b_was_bad = f"b.RawBadR4 b.ConfMem {ConfF5ExitMin:.4f} < + 0 >"
    _prev3_bad = f"{_use_a3} {_a_was_bad} * {_use_b4} {_b_was_bad} * + 0 >"
    _mem_hold_r4 = (
        f"{_prev3_bad} x.ConfMem {ConfF5ExitMin:.4f} < x.CadenceConf {ConfF5ExitMin:.4f} < + 0 > *"
        if (AdaptiveGov and mode3 == "F5") else "0"
    )
    _force_r4 = f"x.RawBadR4 {_mem_hold_r4} + 0 >"
    _adaptive_why = f"x.RawBadR4 1 {_mem_hold_r4} 4 0 ? ?"

    _tsuke_force_s4 = bool(tsuke_on and mode3 not in ("off", "H2") and (tsuke_mode == "S4" or (_gov3_on and not _tsuke_uses_main_f5)))
    _q3s_expr = "x.TsukeHold" if _tsuke_force_s4 else "0"
    if mode3 == "R4":
        _q3r_expr = "1 x.TsukeHold x.TsukeFast * -" if tsuke_on else "1"
        _forced_why_expr = "0"
    elif mode3 == "F5" and _gov3_on:
        if PlainPan3Mode == "full":
            _q3r_expr = "0"
            _forced_why_expr = "0"
        elif PlainPan3Mode == "steady" or _duty_3s <= 0:
            _q3r_expr = "1 x.TsukeHold x.TsukeFast * -" if tsuke_on else "1"
            _forced_why_expr = "1 x.TsukeHold x.TsukeFast * - 2 *" if tsuke_on else "2"
        else:
            _pan_keep_f = f"c.PanHoldSeq {_duty_3s} % 0 ="
            _keep_pan = f"x.R3_0 x.Pan3 * {_pan_keep_f} * {_no_recent_2s} * 1 {_force_r4} - *"
            if ShotProfiles and GovStdDuty > 0:
                _keep_std = f"x.R3_0 1 x.Pan3 - * x.ShotID 1 = * N 3 / floor {GovStdDuty} % 0 = * {_no_recent_2s} * 1 {_force_r4} - *"
                _keep_f3 = f"{_keep_pan} {_keep_std} + 0 >"
            else:
                _keep_f3 = _keep_pan
            _q3r_expr = f"1 x.TsukeHold - 1 {_keep_f3} - *"
            _forced_why_expr = f"1 x.TsukeHold - {_keep_f3} 0 {_force_r4} {_adaptive_why} 2 ? ? *"
    elif mode3 == "F5" and (AdaptiveGov or ShotProfiles):
        _q3r_expr = f"1 x.TsukeHold - {_force_r4} *" if (_q3s_expr != "0" or _tsuke_uses_main_f5) else _force_r4
        _forced_why_expr = f"1 x.TsukeHold - {_adaptive_why} *" if (_q3s_expr != "0" or _tsuke_uses_main_f5) else _adaptive_why
    else:
        _q3r_expr = "0"
        _forced_why_expr = "0"

    _q2_hit = f"z.R2_0 N 2 / floor {_duty_2s} % 0 = *"
    if tsuke_on and _use_neo_static and not TsukeParallax:
        _q2s_expr = "0" if (tsuke_mode == "F5" and mode2 == "full" and _main_can_s4) else "x.TsukeHold"
    elif _duty_2s > 0 and tsuke_on:
        _q2s_expr = f"x.TsukeHold {_q2_hit} *"
    else:
        _q2s_expr = "0"
    _q2r_expr = f"1 x.TsukeHold - {_q2_hit} *" if (_duty_2s > 0 and Budget2sGuard != "tsuke") else "0"

    _q3_clips = [meta_1x, _m1_1x, _m2_1x, _m3_1x, _m4_1x] + ([_pan_seq_clip] if _pan_seq_clip is not None else [])
    meta_1x = core.akarin.PropExpr(
        clips=_q3_clips,
        dict=lambda: dict(
            Q3S=_q3s_expr,
            Q3R=_q3r_expr,
            Q2S=_q2s_expr,
            Q2R=_q2r_expr,
            ForcedR4Why=_forced_why_expr,
            PanHoldSeq="c.PanHoldSeq" if _pan_seq_clip is not None else "0",
        ),
    )

    _m1_1x = _shift_backward(meta_1x, 1)
    _m2_1x = _shift_backward(meta_1x, 2)
    _tk_on = "1" if (TsukeParallax and tsuke_on) else "0"
    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, _m1_1x, _m2_1x],
        dict=lambda: dict(
            Run3S="x.R3_0 x.Q3S * x.R3_1 y.Q3S * + x.R3_2 z.Q3S * + 0 >",
            Run3R="x.R3_0 x.Q3R * x.R3_1 y.Q3R * + x.R3_2 z.Q3R * + 0 >",
            Run2S="x.R2_0 x.Q2S * x.R2_1 y.Q2S * + 0 >",
            Run2R="x.R2_0 x.Q2R * x.R2_1 y.Q2R * + 0 >",
            RunTk=f"{_tk_on} x.R3_0 x.TsukeHold * x.TsukeFast * x.R3_1 y.TsukeHold * y.TsukeFast * + x.R3_2 z.TsukeHold * z.TsukeFast * + x.R2_0 x.TsukeHold * x.TsukeFast * + x.R2_1 y.TsukeHold * y.TsukeFast * + 0 > *",
            RunR4Why="x.R3_0 x.ForcedR4Why x.R3_1 y.ForcedR4Why x.R3_2 z.ForcedR4Why 0 ? ? ?",
            RunFX=("x.R3_0 x.ShotID 4 = * x.R3_1 y.ShotID 4 = * + x.R3_2 z.ShotID 4 = * + 0 >" if (ShotProfiles and FXCopySig) else "0"),
            LatchedConf="x.R3_1 y.CadenceConf x.R3_2 z.CadenceConf x.CadenceConf ? ?",
            LatchedConfMem="x.R3_1 y.ConfMem x.R3_2 z.ConfMem x.ConfMem ? ?",
            LatchedShot="x.R3_1 y.ShotID x.R3_2 z.ShotID x.ShotID ? ?",
        ),
    )

    if _main_dwell_eff:
        meta_1x = core.akarin.PropExpr(
            clips=[meta_1x, _shift_backward(meta_1x, 1), _shift_forward(meta_1x, 1)],
            dict=lambda: dict(UseMain1s="x.UseMain1s y.UseMain1s z.UseMain1s + x.IsFast + 0 > *"),
        )
    if _use_neo_static and not _use_neo_main:
        # (v16.72: skipped when Main is NeoRIFE - no occlusion gate there, so limb frames would pay ~1.7x GPU for resolution only.)
        # A frame goes to Main only if its OWN limb test passes (single-frame routing; the v16.65 neighbour gap-fill was removed in v16.71).
        _neo_limb_chk_1x = "x.SWG x.SWR 0.022000 >= x.DDiff 0.028000 >= ?" if _spw_on else "x.DDiff 0.028000 >="
        meta_1x = core.akarin.PropExpr(
            clips=[meta_1x],
            dict=lambda: dict(NeoLimbMain=f"x.IsMove {_neo_limb_chk_1x} *"),
        )

    # Latched L=3 Q3R/Q3S from start of 3s hold so HoldModel respects 3s pan duty & governor
    _mh1 = _shift_backward(meta_1x, 1)
    _mh2 = _shift_backward(meta_1x, 2)
    meta_1x = core.akarin.PropExpr(
        clips=[meta_1x, _mh1, _mh2],
        dict=lambda: dict(
            HoldQ3R="x.HoldL 3 = x.HoldP 0 = x.Q3R x.HoldP 1 = y.Q3R z.Q3R ? ? 0 ?",
            HoldQ3S="x.HoldL 3 = x.HoldP 0 = x.Q3S x.HoldP 1 = y.Q3S z.Q3S ? ? 0 ?",
            HoldTsuke="x.HoldP 0 = x.TsukeHold x.HoldP 1 = y.TsukeHold z.TsukeHold ? ?",
        ),
    )

    # --- v16.51 ExactDissolvePanGuard (lazy-gated on ExactDissolve==1 so det_shift runs 0x on normal frames) ---
    _guard_on = bool(ExactDissolveMerge and (ExactDissolvePanGuard or PanGuardDiag))
    _guard_veto = False
    if _guard_on:
        try:
            _pan_ev_raw = (
                f"y.PanRaw z.PanRaw + a.PanRaw + {int(PanGuardMinPanRaw)} >= "
                f"y.PanCov {PanHysteresisCov:.4f} >= * "
                f"y.DDiff {PanMinDiff:.6f} y.DarkGain / >= * y.NotCut *"
            )
            if PanEvidenceMode in ("shift", "hybrid") and det_shift is not None:
                _sd = f"{PanShiftDropMin:.4f} >="
                _pan_ev_shift = (
                    f"b.PanShiftDrop {_sd} c.PanShiftDrop {_sd} + d.PanShiftDrop {_sd} + {int(PanGuardMinPanRaw)} >= "
                    f"b.PanShiftCov0 {PanShiftCovMin:.4f} >= * y.NotCut *"
                )
                _pan_ev = f"{_pan_ev_shift} {_pan_ev_raw} + 0 >" if PanEvidenceMode == "hybrid" else _pan_ev_shift
                _guard_eval = core.akarin.PropExpr(
                    clips=[meta_1x, det, det_m1, det_p1, det_shift, _shift_backward(det_shift, 1), _shift_forward(det_shift, 1)],
                    dict=lambda: dict(
                        ExactDissolveRaw="x.ExactDissolve",
                        PanEvidence=_pan_ev,
                        ExactDissolveEff=(f"x.ExactDissolve 1 {_pan_ev} - *" if ExactDissolvePanGuard else "x.ExactDissolve"),
                        PanShiftDrop="b.PanShiftDrop",
                        PanShiftCov0="b.PanShiftCov0",
                    ),
                )
                if _lazy_pan_shift:
                    if PanEvidenceMode == "hybrid":
                        _guard_fast = core.akarin.PropExpr(
                            clips=[meta_1x, det, det_m1, det_p1],
                            dict=lambda: dict(
                                ExactDissolveRaw="x.ExactDissolve",
                                PanEvidence=_pan_ev_raw,
                                ExactDissolveEff="0",
                                PanShiftDrop="0.0",
                                PanShiftCov0="0.0",
                            ),
                        )
                    else:
                        _guard_fast = core.akarin.PropExpr(
                            clips=[meta_1x],
                            dict=lambda: dict(
                                ExactDissolveRaw="x.ExactDissolve",
                                PanEvidence="0",
                                ExactDissolveEff="0",
                                PanShiftDrop="0.0",
                                PanShiftCov0="0.0",
                            ),
                        )
                    meta_1x = core.akarin.Select(
                        clip_src=[_guard_fast, _guard_eval],
                        prop_src=[meta_1x],
                        expr="x.ExactDissolve 0 > 1 0 ?",
                    )
                else:
                    meta_1x = _guard_eval
            else:
                if PanEvidenceMode != "panraw":
                    _log(f"PanEvidenceMode={PanEvidenceMode!r} unavailable (shift probe off); falling back to 'panraw'")
                _pan_ev = _pan_ev_raw
                meta_1x = core.akarin.PropExpr(
                    clips=[meta_1x, det, det_m1, det_p1],
                    dict=lambda: dict(
                        ExactDissolveRaw="x.ExactDissolve",
                        PanEvidence=_pan_ev,
                        ExactDissolveEff=(f"x.ExactDissolve 1 {_pan_ev} - *" if ExactDissolvePanGuard else "x.ExactDissolve"),
                    ),
                )
            _guard_veto = bool(ExactDissolvePanGuard)
            _log(f"ExactDissolvePanGuard active: veto={'ON' if _guard_veto else 'diag-only'} mode={PanEvidenceMode} k={PanGuardMinPanRaw} lazy={_lazy_pan_shift}")
        except Exception:
            _guard_on = False
            _guard_veto = False
            _log("ExactDissolvePanGuard FAILED, using raw ExactDissolve:\n" + traceback.format_exc())
    _XD = "x.ExactDissolveEff" if _guard_veto else "x.ExactDissolve"

    # (v16.71: the PanVecFine fine-pan-vector experiment was removed; det_fine stays None for the HUD owner-clip table)
    _exp_w = min(480, max(128, (src_w // 4 // 2) * 2))
    _exp_h = min(270, max(72, (src_h // 4 // 2) * 2))
    det_fine = None

    meta_2x = core.std.Interleave([meta_1x, meta_1x])

    # Extended uniform timesteps LUT (0..12 match golden v16.49.1 identically; 13..32 serve 4s/5s/K=6..9)
    _BASE_TIMESTEPS = [0.5, 0.25, 0.75, 1.0 / 6.0, 2.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 0.2, 0.4, 0.6, 0.8, 1.0 / 3.0, 2.0 / 3.0]
    _EXT_TIMESTEPS = [
        1.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0, 4.0 / 7.0, 5.0 / 7.0, 6.0 / 7.0,
        0.125, 0.375, 0.625, 0.875,
        1.0 / 9.0, 2.0 / 9.0, 4.0 / 9.0, 5.0 / 9.0, 7.0 / 9.0, 8.0 / 9.0,
        0.1, 0.3, 0.7, 0.9,
    ]
    timesteps = _BASE_TIMESTEPS + _EXT_TIMESTEPS
    _t2_remap_idxs = None
    if Static2sTRemap is not None:
        try:
            _t2r = [float(v_) for v_ in Static2sTRemap]
            if not _use_neo_static:
                _log("Static2sTRemap ignored: needs NeoRIFE on static lane (RIFEMerge is already linear in t)")
            elif mode2 != "full":
                _log("Static2sTRemap ignored: needs Static2s='full' (K=3 slots)")
            elif len(_t2r) != 3 or not (0.0 < _t2r[0] < _t2r[1] < _t2r[2] < 1.0):
                _log(f"Static2sTRemap ignored: need 3 strictly increasing values in (0,1), got {Static2sTRemap}")
            else:
                _t2_remap_idxs = [len(timesteps), len(timesteps) + 1, len(timesteps) + 2]
                timesteps = timesteps + _t2r
                _log(f"Static2sTRemap active: 2s K=3 timesteps (0.25, 0.5, 0.75) -> ({_t2r[0]:.3f}, {_t2r[1]:.3f}, {_t2r[2]:.3f}) | HoldL==2 only")
        except Exception:
            _t2_remap_idxs = None
            _log("Static2sTRemap FAILED, using uniform timesteps:\n" + traceback.format_exc())
    _K_TO_IDXS = {
        1: [0],
        2: [11, 12],
        3: [1, 0, 2],
        4: [7, 8, 9, 10],
        5: [3, 4, 0, 5, 6],
        6: [13, 14, 15, 16, 17, 18],
        7: [19, 1, 20, 0, 21, 2, 22],
        8: [23, 24, 11, 25, 26, 12, 27, 28],
        9: [29, 7, 30, 8, 0, 9, 31, 10, 32],
    }

    def _lut_case(var_j: str, k: int) -> str:
        idxs = _K_TO_IDXS[k]
        if k == 1:
            return str(idxs[0])
        expr = "".join(f"{var_j} {j} = {idxs[j - 1]} " for j in range(1, k))
        expr += f"{idxs[-1]}" + (" ?" * (k - 1))
        return expr

    if _use_neo_static and not _use_neo_main:
        _main_or_limb = "x.UseMain1s x.NeoLimbMain + 0 >"
    else:
        _main_or_limb = "x.UseMain1s"

    if SkipStaticRife:
        odd_fallback = f"{_main_or_limb} 1 x.IsMove 2 0 ? ?" if (AntiPingPong1s and static_active) else "x.IsMove 1 0 ?"
    else:
        odd_fallback = (
            f"{_main_or_limb} 1 x.IsMove x.IsDup + 0 > 2 0 ? ?"
            if (AntiPingPong1s and static_active)
            else "x.IsMove x.IsDup + 0 > 1 0 ?"
        )

    c31 = 1 if mode3 in ("F5", "R4") else 0
    c32 = c31
    h31 = 1 if mode3 == "H2" else 0
    h32 = h31
    c20 = 1 if mode2 == "full" else 0
    c21 = 1 if mode2 in ("full", "balanced") else 0
    h21 = 1 if mode2 == "half" else 0

    _c30_full = "1 x.Run3R - x.Run3S + 0 >" if (mode3 in ("F5", "R4")) else "0"
    any_odd = "x.R3_0 x.R3_1 + x.R3_2 + x.R2_0 x.R2_1 + + 0 >"
    comp_odd = f"x.R3_0 {_c30_full} * x.R3_1 {c31} * + x.R3_2 {c32} * + x.R2_0 {c20} * 1 x.Run2R - * + x.R2_1 {c21} * + 0 >"
    hold_odd = f"x.R3_1 {h31} * x.R3_2 {h32} * + x.R2_1 {h21} * + 0 >"
    odd_tail = f"x.B3_1 5 {odd_fallback} ?"
    odd_pick = f"{any_odd} {comp_odd} 2 {hold_odd} 3 0 ? ? {odd_tail} ?"
    _main_comp_gate = "x.R3_0 x.R3_1 + x.R3_2 + x.R2_0 + x.R2_1 + 0 >"
    if _use_neo_static:
        # When static runs nogate NeoRIFE: route cel-step transitions and Tsuke F5/F3/S4/S2 composite slots to occlusion-gated Main RIFE(426)
        _s4_odd_gate = (
            f" x.Run3S 1 x.RunTk - * x.R3_1 x.R3_2 + 0 > * +"
            if _main_can_s4 else ""
        )
        _odd_tsuke_main = f"x.RunTk {any_odd} * x.Run2S 1 x.RunTk - * x.R2_1 * +{_s4_odd_gate} 0 >"
        odd_pick = f"{_odd_tsuke_main} 1 {odd_pick} ?"
    even_merge = "x.R3_1 1 x.Run3S - * x.R3_2 + x.R2_1 1 x.Run2S - * + 0 > 1 x.RunTk - * 0 >"
    _even_merge_pick = (
        "x.Run3S x.R3_2 * 1 2 ?"
        if (_use_neo_static and _main_can_s4) else "2"
    )
    even_pick = f"{even_merge} {_even_merge_pick} x.B2_1 x.B3_2 + 0 > 4 0 ? ?"
    _fx_copy = "x.RunFX x.IsFlash + x.PopCopy + x.SmearCopy + 0 >"

    # Legacy golden picks & masks
    _legacy_pick_expr = f"{_fx_copy} 0 {_XD} N 2 % 6 0 ? N 2 % {odd_pick} {even_pick} ? ? ?"
    _oft_a_legacy = (
        "x.RunTk 0 "
        "x.R3_1 1 x.Run3S - * x.R3_2 2 x.Run3S - * + x.R2_1 1 x.Run2S - * + "
        "?"
    )
    _oft_b_raw = "x.R3_0 N 2 % * 1 x.Run3S - * 2 x.R3_1 x.R2_0 N 2 % * 1 x.Run2S - * + 0 > 1 0 ? ?"
    _oft_b_legacy = f"x.RunTk 0 {_oft_b_raw} ?"

    _mask_odd_r = "x.R3_2 6 x.R3_1 0 0 ? ?" if R4Exact else "x.R3_2 10 x.R3_1 8 0 ? ?"
    _mask_odd_s = "x.R3_2 2 x.R3_1 1 0 ? ?"
    _mask_odd_f = "x.R3_2 6 x.R3_0 3 x.R2_1 1 x.Run2S - * x.Run2R 12 2 ? x.R2_0 1 x.Run2S - * 1 0 ? ? ? ?"
    _mask_odd_raw = f"x.RunTk 0 x.Run3R {_mask_odd_r} x.Run3S {_mask_odd_s} {_mask_odd_f} ? ? ?"

    _mask_even_r = "x.R3_2 12 x.R3_1 11 0 ? ?" if R4Exact else "x.R3_2 9 x.R3_1 7 0 ? ?"
    _mask_even_f = "x.R3_2 5 x.R3_1 4 x.R2_1 x.Run2R * 11 0 ? ? ?"
    _mask_even_raw = f"x.RunTk 0 x.Run3R {_mask_even_r} x.Run3S 0 {_mask_even_f} ? ? ?"
    _mask_idx_legacy = f"N 2 % {_mask_odd_raw} {_mask_even_raw} ? 0 max 12 min"

    # HoldModel (p, L) expressions (uniform K-slot distribution s < c ? Copy : RIFE((s - c + 1) / (K + 1)))
    _k2 = _hold_k_map[2]
    _k3_base = _hold_k_map[3]
    _k3_hi = 5 if (mode3 == "F5" and not _gov3_on) else (5 if (mode3 == "F5" and _gov3_on and PlainPan3Mode != "steady") else _k3_base)
    _k4 = _hold_k_map[4]
    _k5 = _hold_k_map[5]
    _s_expr = "x.HoldP 2 * N 2 % +"
    _k3_dyn = (
        f"x.HoldQ3R 0 = x.HoldTsuke 0 = * {_k3_hi} {min(_k3_base, 4)} ?"
        if mode3 == "F5" else str(_k3_base)
    )
    _hold_k_expr = (
        f"x.HoldL 1 = 1 "
        f"x.HoldL 2 = {_k2} "
        f"x.HoldL 3 = {_k3_dyn} "
        f"x.HoldL 4 = {_k4} "
        f"x.HoldL 5 = {_k5} 0 ? ? ? ? ?"
    )
    _hold_tsuke_hit = "x.RunTk x.Run3S + x.Run2S + 0 >"
    _hold_orbit_hit = "x.B2_1 x.B3_1 + x.B3_2 + 0 >"
    _hold_special = f"{_hold_tsuke_hit} {_hold_orbit_hit} + 0 >"
    # Active (p, L) drives 2s..5s uniform holds while preserving FXCopy, ExactDissolve, Tsuke S(4), and Orbit overrides
    _k_reach = sorted(set([k for k in (_k2, _k3_base, _k3_hi, _k4, _k5) if 1 <= k <= 9]))
    if _k_reach:
        _j_rpn = f"{_s_expr} 2 x.HoldL * {_hold_k_expr} - - 1 + j!"
        def _lut_case_hold(kv_):
            if kv_ == 3 and _t2_remap_idxs is not None:
                _rm = f"j@ 1 = {_t2_remap_idxs[0]} j@ 2 = {_t2_remap_idxs[1]} {_t2_remap_idxs[2]} ? ?"
                return f"x.HoldL 2 = {_rm} {_lut_case('j@', 3)} ?"
            return _lut_case("j@", kv_)

        _idx_by_k = "".join(f"hk@ {kv} = {_lut_case_hold(kv)} " for kv in _k_reach[:-1]) + _lut_case_hold(_k_reach[-1]) + (" ?" * (len(_k_reach) - 1))
        _hold_mask_active = (
            f"{_hold_k_expr} hk! {_j_rpn} "
            f"x.HoldValid hk@ 0 > * j@ 0 > * j@ hk@ <= * "
            f"{_idx_by_k} 0 ?"
        )
    else:
        _hold_mask_active = "0"
    _use_hold_active = f"x.HoldValid x.HoldL 2 >= * {_hold_k_expr} 0 > * 1 {_hold_special} - * 1 {_XD} - * 1 {_fx_copy} - *"
    # ONE pick function. Active hold slots (valid L>=2 hold, no FX/ExactDissolve/Tsuke/Orbit override, K>0) take the pure (p, L) lane:
    # static if s >= 2L-K else a source copy. Everything else falls through to the cadence/composite pick (_legacy_pick_expr).
    # (Equivalent to the v16.70 nested "shadow" expression, whose other branches were unreachable behind the _use_hold_active gate.)
    _rife_pick_expr = f"{_use_hold_active} {_s_expr} 2 x.HoldL * {_hold_k_expr} - >= 2 0 ? {_legacy_pick_expr} ?"
    _oft_a_raw = f"{_use_hold_active} x.HoldP {_oft_a_legacy} ?"
    _oft_b_raw = f"{_use_hold_active} x.HoldQ {_oft_b_legacy} ?"
    _mask_idx_expr = f"{_use_hold_active} {_hold_mask_active} {_mask_idx_legacy} ? 0 max {len(timesteps) - 1} min"

    _max_oft = 4

    _diag_model_expr = f"{_rife_pick_expr} p! p@ 0 = 0 p@ 1 = 1 p@ 6 = 3 2 ? ? ?"
    _in_3s = "x.R3_0 x.R3_1 + x.R3_2 + 0 >"
    _in_2s = "x.R2_0 x.R2_1 + 0 >"
    _diag_cad_expr = (
        f"{_rife_pick_expr} p! "
        f"p@ 0 = 0 "
        f"p@ 1 = 1 "
        f"p@ 6 = 9 "
        f"p@ 4 >= 7 "
        f"p@ 3 = 6 "
        + "x.HoldValid x.HoldL 4 >= * 10 "
        + f"x.Run3S 0 > 5 "
        f"x.Run3R 0 > 4 "
        f"{_in_3s} 3 "
        f"{_in_2s} 2 8 ? ? ? ? ? ? ? ? ?"
        + " ?"
    )
    _diag_gov_expr = (
        f"1 x.NotCut - 5 "
        f"{_fx_copy} 4 "
        f"{_XD} 7 "
        f"x.Run3S x.Run2S + 0 > 2 "
        f"x.RunR4Why 2 = x.Run2R + 0 > 1 "
        f"x.RunR4Why 1 = 3 "
        f"x.RunR4Why 4 = 6 0 ? ? ? ? ? ? ?"
    )
    _diag_reject_expr = (
        f"{_fx_copy} 3 "
        f"x.Run3S 0 > 4 "
        f"x.RunR4Why 2 = 2 "
        f"x.RunR4Why 1 = 1 "
        f"x.RunR4Why 4 = 6 "
        f"x.IsPanHold x.UseMain1s 0 = * 5 0 ? ? ? ? ? ?"
    )

    _t_lut_rpn = "0.0 tv! " + " ".join(f"mi@ {idx} = {timesteps[idx]:.8f} tv@ ? tv!" for idx in range(len(timesteps))) + " tv@"
    _main_gt_expr = (
        f"{_main_comp_gate} 1 x.RunTk - * {_t_lut_rpn} 0.5 ?"
        if _main_can_s4 else "0.5"
    )
    _ghost_t_expr = (
        f"{_rife_pick_expr} gp! "
        f"{_mask_idx_expr} mi! "
        f"gp@ 1 = {_main_gt_expr} gp@ 2 = {_t_lut_rpn} 0.0 ? ?"
    )

    meta_2x = core.akarin.PropExpr(
        clips=[meta_2x],
        dict=lambda: dict(
            RifeMergeAOft=f"{_oft_a_raw} 0 max {_max_oft} min",
            RifeMergeBOft=f"{_oft_b_raw} 0 max {_max_oft} min",
            RifeMergeMaskIdx=_mask_idx_expr,
            RifePick=_rife_pick_expr,
            GhostT=_ghost_t_expr,
            HoldK=_hold_k_expr,
            DiagShot="x.LatchedShot",
            DiagCadence=_diag_cad_expr,
            DiagReject=_diag_reject_expr,
            DiagGov=_diag_gov_expr,
            DiagModel=_diag_model_expr,
            CadenceConf="x.LatchedConf",
            ConfMem="x.LatchedConfMem",
            OutputParity="N 2 %",
            IsMove="x.IsMove",
            OddAny=any_odd,
            OddComposite=comp_odd,
            OddHold=hold_odd,
            OddFallback=odd_fallback,
            EvenMerge=even_merge,
            EvenOrbit="x.B2_1 x.B3_2 + 0 >",
        ),
    )

    # --- v16.59 SlowPanWalkBridge geometry (pure function; the PropExpr below is only built when _spw_bridge_on) ---
    # RifeMergeAOft = HoldP (A = F[n-P]); RifeMergeBOft = HoldQ (B = F[n+Q+1], clip index Q <-> shift Q+1). Hold length L = P+Q+1, so AOft+BOft = L-1.
    # S = sum of the per-pair pan vectors over the A->B intervals k = n-P .. n+Q (identical set for every frame of one hold, so mid-hold frames cannot flicker).
    # Bridge only on static-lane slots (RifePick==2) of SPW-detected 2s/3s holds (SWIn) whose every included interval has SWFine=1.
    # <<SPW_GLOBAL_BEGIN>>
    def _spw_global_exprs():
        nm_ = {-3: "m3", -2: "m2", -1: "m1", 0: "0", 1: "p1", 2: "p2", 3: "p3"}
        ks_ = (-3, -2, -1, 0, 1, 2, 3) if _spw_use4 else (-2, -1, 0, 1, 2)  # v16.77: window = hold length-1 each side (+-2 for <=3s, +-3 with 4s)
        ind_ = lambda k_: f"x.RifeMergeAOft {k_} + 0 >= x.RifeMergeBOft {-k_} + 0 >= *"
        def sum_(ax_):
            terms_ = [f"{ind_(k_)} x.SW{ax_}{nm_[k_]} *" for k_ in ks_]
            return terms_[0] + "".join(f" {p_} +" for p_ in terms_[1:])
        fine_ = [f"1 {ind_(k_)} 1 x.SWF{nm_[k_]} - * -" for k_ in ks_]
        ok_ = (
            f"x.RifePick 2 = x.RifeMergeAOft x.RifeMergeBOft + 1 >= * x.RifeMergeAOft x.RifeMergeBOft + {3 if _spw_use4 else 2} <= * "
            "x.SWIn 0 > * "
            + fine_[0] + "".join(f" {p_} *" for p_ in fine_[1:]) + " *"
        )
        return dict(SWBr=ok_, SWBrX=f"{ok_} {sum_('X')} 0 ?", SWBrY=f"{ok_} {sum_('Y')} 0 ?")
    # <<SPW_GLOBAL_END>>
    if _spw_bridge_on:
        try:
            meta_2x = core.akarin.PropExpr(clips=[meta_2x], dict=lambda: _spw_global_exprs())
        except Exception:
            _spw_bridge_on = False
            _log("SlowPanWalkBridge geometry props FAILED, bridge disabled:\n" + traceback.format_exc())

    restrain_on = bool(_eff_limb_restrain < 1.0 and static_active)
    _oft_a_range = (0, 1, 2, 3, 4)
    _oft_b_range = (1, 2, 3, 4, 5)

    prx_a = prx_b = None
    if restrain_on:
        try:
            prx = core.resize.Bilinear(
                det_y,
                width=max(16, src_w // RestrainDiv),
                height=max(16, src_h // RestrainDiv),
                format=vs.GRAY8,
            )
            _prx_a_clips = [core.std.Interleave([prx, prx])] + [
                core.std.Interleave([_shift_backward(prx, k), _shift_backward(prx, k)]) for k in _oft_a_range[1:]
            ]
            prx_a = core.akarin.Select(clip_src=_prx_a_clips, prop_src=[meta_2x], expr="x.RifeMergeAOft")
            prx_shifted = [core.std.Interleave([_shift_forward(prx, k), _shift_forward(prx, k)]) for k in _oft_b_range]
            prx_b = core.akarin.Select(clip_src=prx_shifted, prop_src=[meta_2x], expr="x.RifeMergeBOft")
        except Exception:
            _log("limb-restraint proxies FAILED, restraint disabled:\n" + traceback.format_exc())
            restrain_on = False

    _limb_diag = {}

    def _restrain_mask(merge_mask, pw_, ph_):
        gain = 255.0 / max(1.0, float(RestrainD1 - RestrainD0))
        lm0 = core.akarin.Expr([prx_a, prx_b], f"x y - abs {float(RestrainD0):.1f} - {gain:.4f} * 0 max 255 min")
        cov = core.std.PlaneStats(lm0, prop="C")
        lm = core.std.BoxBlur(core.std.Maximum(lm0), hradius=2, vradius=2)
        _limb_diag["cov"] = cov
        _limb_diag["lm"] = core.std.PlaneStats(lm, prop="M")
        t_lo = core.akarin.Select(
            clip_src=[core.std.BlankClip(lm, format=vs.GRAYH, color=t, length=target_len) for t in timesteps],
            prop_src=[meta_2x],
            expr="x.RifeMergeMaskIdx",
        )
        r_lo = core.akarin.Expr(
            [t_lo, lm],
            f"y 255 / {1.0 - _eff_limb_restrain:.4f} * w! x dup * 3 2 x * - * x - w@ * x +",
            format=vs.GRAYH,
        )
        restrained = core.resize.Bilinear(r_lo, width=pw_, height=ph_)
        return core.akarin.Select(
            clip_src=[restrained, merge_mask],
            prop_src=[cov, meta_2x],
            expr=f"y.TsukeHold y.Run3S + y.Run2S + 0 > x.CAverage {RestrainPanCoverage:.4f} > + 0 > 1 0 ?",
        )

    # --- v16.55 SlowPanWalkBridge helpers (pure functions: no clip/node is created unless _spw_bridge_on) ---
    # <<SPW_LANE_BEGIN>>
    _spw_res = 2 if SlowPanWalkHalfPx else 1

    def _spw_q(val_, lo_, hi_):
        # integer quantiser in RPN (no floor/round op): 0..(hi-lo); the zero-shift entry sits at index -lo
        return f"{val_} qv! 0 " + " ".join(f"qv@ {k_ - 0.5:.1f} >= +" for k_ in range(lo_ + 1, hi_ + 1))

    def _spw_lane_exprs(sx_, sy_):
        r_ = float(_spw_res)
        ok_ = (
            "x.SWBr 0 > x.RifePick 2 = * "
            f"x.SWBrX abs {10.4 / sx_:.4f} <= * x.SWBrY abs {10.4 / sy_:.4f} <= * ok!"
        )
        _t_post = (
            f"x.RifeMergeMaskIdx {_t2_remap_idxs[0]} = 0.25 "
            f"x.RifeMergeMaskIdx {_t2_remap_idxs[1]} = 0.50 "
            f"x.RifeMergeMaskIdx {_t2_remap_idxs[2]} = 0.75 "
            f"x.GhostT ? ? ?"
            if _t2_remap_idxs is not None else "x.GhostT"
        )
        return dict(
            SWPreX=f"{ok_} " + _spw_q(f"ok@ x.SWBrX {sx_ * r_:.6f} * 0 ?", -10 * _spw_res, 10 * _spw_res),
            SWPreY=f"{ok_} " + _spw_q(f"ok@ x.SWBrY {sy_ * r_:.6f} * 0 ?", -10 * _spw_res, 10 * _spw_res),
            SWPostX=f"{ok_} " + _spw_q(f"ok@ 0 {_t_post} x.SWBrX * {sx_ * r_:.6f} * - 0 ?", -9 * _spw_res, 9 * _spw_res),
            SWPostY=f"{ok_} " + _spw_q(f"ok@ 0 {_t_post} x.SWBrY * {sy_ * r_:.6f} * - 0 ?", -9 * _spw_res, 9 * _spw_res),
        )

    def _spw_tap(s_, axis_):
        return "x" if s_ == 0 else (f"x[{s_},0]" if axis_ == "x" else f"x[0,{s_}]")

    def _spw_bank_expr(h_, axis_):
        # bank entry h (units of 1/_spw_res px): out(p) = in(p + h/_spw_res); odd half steps = mean of the two neighbouring integer taps
        if h_ % _spw_res == 0:
            return _spw_tap(h_ // _spw_res, axis_)
        s0_ = h_ // _spw_res
        return f"{_spw_tap(s0_, axis_)} {_spw_tap(s0_ + 1, axis_)} + 2 /"
    # <<SPW_LANE_END>>

    def _spw_bank(clip_, lo_, hi_, axis_):
        return [clip_ if h_ == 0 else core.akarin.Expr([clip_], _spw_bank_expr(h_, axis_)) for h_ in range(lo_, hi_ + 1)]

    def _spw_shift(clip_, meta_, px_, py_, rx_, ry_):
        cx_ = core.akarin.Select(clip_src=_spw_bank(clip_, -rx_ * _spw_res, rx_ * _spw_res, "x"), prop_src=[meta_], expr=f"x.{px_}")
        return core.akarin.Select(clip_src=_spw_bank(cx_, -ry_ * _spw_res, ry_ * _spw_res, "y"), prop_src=[meta_], expr=f"x.{py_}")

    def _build_static_lane(tag, wh):
        w_, h_ = wh
        fit_wh = _fit_dims_even(src_w, src_h, w_, h_, PreserveAspectInInference)
        aspect_borders = _canvas_borders(fit_wh, (w_, h_))
        pad_w = (-w_) % _stat_align
        pad_h = (-h_) % _stat_align
        pw_, ph_ = w_ + pad_w, h_ + pad_h

        rgbh = _resize_clip(
            src_clip, fit_wh[0], fit_wh[1], vs.RGBH, StaticDownResizer, matrix_in_s=matrix_name, dither_type="none"
        )
        rgbh = _pad_to_canvas(rgbh, w_, h_, aspect_borders)
        rgbh_pad = _pad_mod(rgbh, pad_w, pad_h)

        _merge_a_clips = [core.std.Interleave([rgbh_pad, rgbh_pad])] + [
            core.std.Interleave([_shift_backward(rgbh_pad, k), _shift_backward(rgbh_pad, k)]) for k in _oft_a_range[1:]
        ]
        _merge_b_clips = [
            core.std.Interleave([_shift_forward(rgbh_pad, k), _shift_forward(rgbh_pad, k)]) for k in _oft_b_range
        ]
        merge_a = core.akarin.Select(clip_src=_merge_a_clips, prop_src=[meta_2x], expr="x.RifeMergeAOft")
        merge_b = core.akarin.Select(clip_src=_merge_b_clips, prop_src=[meta_2x], expr="x.RifeMergeBOft")
        _spw_meta = None
        if _spw_bridge_on:
            try:
                _spw_meta = core.akarin.PropExpr(
                    clips=[meta_2x],
                    dict=lambda: _spw_lane_exprs(fit_wh[0] / float(src_w), fit_wh[1] / float(src_h)),
                )
                if SlowPanWalkBridgeSelfTest:
                    _t_st = time.perf_counter()
                    _spw_shift(merge_a, _spw_meta, "SWPostX", "SWPostY", 9, 9)  # dev-only construction check of the post bank (result discarded)
                    _log(f"SlowPanWalkBridge self-test: post bank constructed in {time.perf_counter() - _t_st:.3f}s on {tag} lane")
                merge_b = _spw_shift(merge_b, _spw_meta, "SWPreX", "SWPreY", 10, 10)
                _log(f"SlowPanWalkBridge active on {tag} lane (pre-align B by -S, post-shift by +t*S; integer lane px, edge-replicated)")
            except Exception:
                _spw_meta = None
                _log("SlowPanWalkBridge FAILED on this lane, continuing without it:\n" + traceback.format_exc())
        mask_clips = [core.std.BlankClip(rgbh_pad, format=vs.GRAYH, color=t, length=target_len) for t in timesteps]
        merge_mask = core.akarin.Select(clip_src=mask_clips, prop_src=[meta_2x], expr="x.RifeMergeMaskIdx")
        if restrain_on:
            try:
                merge_mask = _restrain_mask(merge_mask, pw_, ph_)
                _log(f"limb restraint x{_eff_limb_restrain:.2f} active on {tag} lane")
            except Exception:
                _log("limb-restraint mask FAILED, using plain timesteps:\n" + traceback.format_exc())

        node, static_impl = _run_lane_interp(tag, merge_a, merge_b, merge_mask, trt_static_kwargs, StaticScale, _use_neo_static)
        if _spw_meta is not None:
            node = _spw_shift(node, _spw_meta, "SWPostX", "SWPostY", 9, 9)
        node = _crop_mod(node, pad_w, pad_h)
        node = _crop_borders(node, aspect_borders)
        _log(f"{tag} {static_impl} cropped back to {fit_wh[0]}x{fit_wh[1]}")

        yuv = _resize_clip(
            node, src_w, src_h, target_fmt, StaticUpResizer, matrix_s=matrix_name, dither_type=out_dither
        )
        yuv = _apply_luma_recovery(yuv, StaticEdgeSharpen)
        return core.std.AssumeFPS(yuv, fpsnum=out_fps.numerator, fpsden=out_fps.denominator), static_impl

    lane_h_list = [static_h] + [h for h in (1080, 960, 896, 832, 768, 704, 640) if h < static_h]
    merge_yuv = src_2x
    _static_impl = "OFF"
    if static_active:
        for _i, _h in enumerate(lane_h_list):
            _wh = _scaled_dims(src_w, src_h, _h, AlignMod64, _stat_max_w)
            try:
                merge_yuv, _static_impl = _build_static_lane("2s/3s", _wh)
                stat_wh = _wh
                break
            except Exception:
                _log(f"static lane @ {_wh[0]}x{_wh[1]} FAILED:\n" + traceback.format_exc())
                if _i == len(lane_h_list) - 1:
                    raise
        if stat_wh != _scaled_dims(src_w, src_h, static_h, AlignMod64, _stat_max_w):
            _log(f"static lane fell back to {stat_wh[0]}x{stat_wh[1]}")
    else:
        _log("static lane disabled (Static2s='off', Static3s='off')")

    _main_multi_on = f"x.RifePick 1 = {_main_comp_gate} * 1 x.RunTk - *"
    _main_a_expr = f"{_main_multi_on} x.RifeMergeAOft 2 min 0 max 0 ?"
    _main_b_expr = f"{_main_multi_on} x.RifeMergeBOft 2 min 0 max 0 ?"
    _main_mask_expr = f"{_main_multi_on} x.RifeMergeMaskIdx 6 min 0 max 0 ?"

    src_rife_rgbh = _resize_clip(
        src_clip, main_fit_wh[0], main_fit_wh[1], vs.RGBH, MainResizer, matrix_in_s=matrix_name, dither_type="none"
    )
    src_rife_rgbh = _pad_to_canvas(src_rife_rgbh, rife_wh[0], rife_wh[1], main_borders)
    rife_2x_rgbh = None
    _main_impl = f"RIFE({ModelID})"
    _main_merge_built = False
    if MainLaneImpl == "merge":
        try:
            m_pad_w = (-rife_wh[0]) % _main_align
            m_pad_h = (-rife_wh[1]) % _main_align
            m_src_pad = _pad_mod(src_rife_rgbh, m_pad_w, m_pad_h)
            if _main_can_s4:
                _m_a_clips = [core.std.Interleave([m_src_pad, m_src_pad])] + [
                    core.std.Interleave([_shift_backward(m_src_pad, _k), _shift_backward(m_src_pad, _k)])
                    for _k in (1, 2)
                ]
                _m_b_clips = [
                    core.std.Interleave([_shift_forward(m_src_pad, _k), _shift_forward(m_src_pad, _k)])
                    for _k in (1, 2, 3)
                ]
                _m_mask_clips = [
                    core.std.BlankClip(m_src_pad, format=vs.GRAYH, color=timesteps[_ti], length=target_len)
                    for _ti in range(7)
                ]
                m_a = core.akarin.Select(clip_src=_m_a_clips, prop_src=[meta_2x], expr=_main_a_expr)
                m_b = core.akarin.Select(clip_src=_m_b_clips, prop_src=[meta_2x], expr=_main_b_expr)
                m_mask = core.akarin.Select(clip_src=_m_mask_clips, prop_src=[meta_2x], expr=_main_mask_expr)
            else:
                m_a = core.std.Interleave([m_src_pad, m_src_pad])
                m_next = _shift_forward(m_src_pad, 1)
                m_b = core.std.Interleave([m_next, m_next])
                m_mask = core.std.BlankClip(m_src_pad, format=vs.GRAYH, color=0.5, length=target_len)
            m_node, _main_impl = _run_lane_interp("main", m_a, m_b, m_mask, trt_main_kwargs, 1.0, _use_neo_main)
            rife_2x_rgbh = _crop_mod(m_node, m_pad_w, m_pad_h)
            _main_merge_built = True
        except Exception:
            _log(f"WARNING: main {_main_impl} FAILED, falling back to RIFE(multi=2):\n" + traceback.format_exc())
            _main_impl = f"RIFE({ModelID})"
            rife_2x_rgbh = None
    if rife_2x_rgbh is None:
        _log("building main RIFE(multi=2) node...")
        rife_2x_rgbh = _call_filtered(
            vsmlrt.RIFE,
            src_rife_rgbh,
            multi=2,
            model=ModelID,
            backend=_new_backend(trt_main_kwargs),
            video_player=True,
            _implementation=2,
        )
        _log("main RIFE node created OK")

    if rife_2x_rgbh.num_frames < target_len:
        rife_2x_rgbh = rife_2x_rgbh + rife_2x_rgbh[-1] * (target_len - rife_2x_rgbh.num_frames)
    elif rife_2x_rgbh.num_frames > target_len:
        rife_2x_rgbh = rife_2x_rgbh[:target_len]
    rife_2x_rgbh = _crop_borders(rife_2x_rgbh, main_borders)

    rife_2x_yuv = _resize_clip(
        rife_2x_rgbh, src_w, src_h, target_fmt, MainResizer, matrix_s=matrix_name, dither_type=out_dither
    )
    rife_2x_yuv = _apply_luma_recovery(rife_2x_yuv, MainEdgeSharpen)
    rife_2x_yuv = core.std.AssumeFPS(rife_2x_yuv, fpsnum=out_fps.numerator, fpsden=out_fps.denominator)

    # v16.67 internal perf switches (not Quick Config knobs). False = exact v16.66 graph for A/B timing.
    _PERF_LOCK_FUSED = True    # fuse strict despeckle + interp-mean validation into one Expr (identical mask, one fewer full-res plane/node)
    _PERF_GHOST_V1667 = True   # lane-guard GhostGate back-requests; skip GhostPeak PlaneStats unless diagnostics are on
    _log(f"v16.67 perf paths: lock_fused={_PERF_LOCK_FUSED} ghost_lane_guard={_PERF_GHOST_V1667}")

    def _lock_pair(interp_clip, anchor_clip, ya_clip, yb_clip, interleave_1x: bool, measure_lk: bool, fade_gate=None):
        _bits = src_clip.format.bits_per_sample
        _scale = float(1 << max(0, _bits - 8))
        _peak = (1 << _bits) - 1
        _tol = StaticLockTol * _scale
        _edge = StaticLockEdge * _scale
        if StaticLockStrict:
            _patch_tol = StaticLockTol * 1.35 * _scale
            _interp_tol = max(StaticLockEdge * 1.20, StaticLockTol * 4.0) * _scale
            _a_mean = "x[-1,-1] x[0,-1] + x[1,-1] + x[-1,0] + x + x[1,0] + x[-1,1] + x[0,1] + x[1,1] + 9 /"
            _b_mean = "y[-1,-1] y[0,-1] + y[1,-1] + y[-1,0] + y + y[1,0] + y[-1,1] + y[0,1] + y[1,1] + 9 /"
            _ab_patch = (
                "x[-1,-1] y[-1,-1] - abs x[0,-1] y[0,-1] - abs + x[1,-1] y[1,-1] - abs + "
                "x[-1,0] y[-1,0] - abs + x y - abs + x[1,0] y[1,0] - abs + "
                "x[-1,1] y[-1,1] - abs + x[0,1] y[0,1] - abs + x[1,1] y[1,1] - abs + 9 /"
            )
            _expr = (
                f"x y - abs {_tol:.4f} <= "
                f"{_a_mean} x - abs {_edge:.4f} > * "
                f"{_b_mean} y - abs {_edge:.4f} > * "
                f"{_ab_patch} {_patch_tol:.4f} <= * "
                f"{_peak} 0 ?"
            )
            _mask = core.akarin.Expr([ya_clip, yb_clip], _expr)
            _nb_sum = "x[-1,-1] x[0,-1] + x[1,-1] + x[-1,0] + x[1,0] + x[-1,1] + x[0,1] + x[1,1] +"
            _iy_mean = "y[-1,-1] y[0,-1] + y[1,-1] + y[-1,0] + y + y[1,0] + y[-1,1] + y[0,1] + y[1,1] + 9 /"
            _ay_mean = "z[-1,-1] z[0,-1] + z[1,-1] + z[-1,0] + z + z[1,0] + z[-1,1] + z[0,1] + z[1,1] + 9 /"
            if _PERF_LOCK_FUSED:
                # v16.67: despeckle (8-neighbour >= 2 survivors) and interp-mean vs anchor-mean validation fused into ONE pass.
                # Per-pixel result is identical to the v16.66 two-pass chain: out = peak iff (m>0) & (nb(m)>=2*peak-0.5) & (|mean(interp)-mean(anchor)|<=tol).
                # Interleave happens before the fused pass; despeckle is per-frame so ordering vs Interleave does not change any pixel.
                if interleave_1x:
                    _mask = core.std.Interleave([_mask, _mask])
                    _ya_2x = core.std.Interleave([ya_clip, ya_clip])
                else:
                    _ya_2x = ya_clip
                _interp_y = core.std.ShufflePlanes(interp_clip, 0, vs.GRAY)
                _mask = core.akarin.Expr(
                    [_mask, _interp_y, _ya_2x],
                    f"x 0 > {_nb_sum} {2 * _peak - 0.5:.4f} >= * "
                    f"{_iy_mean} {_ay_mean} - abs {_interp_tol:.4f} <= * {_peak} 0 ?",
                )
            else:
                _mask = core.akarin.Expr([_mask], f"x 0 > {_nb_sum} {2 * _peak - 0.5:.4f} >= * {_peak} 0 ?")
                if interleave_1x:
                    _mask = core.std.Interleave([_mask, _mask])
                    _ya_2x = core.std.Interleave([ya_clip, ya_clip])
                else:
                    _ya_2x = ya_clip
                _interp_y = core.std.ShufflePlanes(interp_clip, 0, vs.GRAY)
                _mask = core.akarin.Expr(
                    [_mask, _interp_y, _ya_2x],
                    f"x 0 > {_iy_mean} {_ay_mean} - abs {_interp_tol:.4f} <= * {_peak} 0 ?",
                )
        else:
            _expr = (
                f"x y - abs {_tol:.4f} <= "
                f"x[-1,-1] x[0,-1] + x[1,-1] + x[-1,0] + x + x[1,0] + x[-1,1] + x[0,1] + x[1,1] + 9 / x - abs {_edge:.4f} > "
                f"* {_peak} 0 ?"
            )
            _mask = core.akarin.Expr([ya_clip, yb_clip], _expr)
            if interleave_1x:
                _mask = core.std.Interleave([_mask, _mask])
        _planes = [0, 1, 2] if StaticLockChroma else [0]
        _locked = core.std.MaskedMerge(interp_clip, anchor_clip, _mask, planes=_planes, first_plane=True)
        _unlock_expr = "x.LockFade x.IsFade + x.LockBoil +" + (" x.IsPanHold x.PanCov 0.5 >= * +" if LockUnlockOnPan else "") + " 0 >"
        if fade_gate is not None:
            _locked = core.akarin.Select(
                clip_src=[_locked, interp_clip],
                prop_src=[fade_gate],
                expr=_unlock_expr,
            )
        if measure_lk:
            _lk_src = core.akarin.Expr([_mask], f"x {_peak} /", format=vs.GRAYS)
            if fade_gate is not None:
                _lk_src = core.akarin.Select(
                    clip_src=[_lk_src, core.std.BlankClip(_lk_src, color=0.0)],
                    prop_src=[fade_gate],
                    expr=_unlock_expr,
                )
            _lk_stat = core.std.PlaneStats(_lk_src, prop="LK")
            _locked = core.std.CopyFrameProps(_locked, _lk_stat, props=["LKAverage"])
        return core.std.AssumeFPS(_locked, fpsnum=out_fps.numerator, fpsden=out_fps.denominator)

    _measure_lk = bool(DiagHUD or TsukeDebug or AuditPropPassthrough)
    _main_locked = False
    _stat_locked = False
    if StaticLockMode != "off":
        if StaticLockMode in ("main", "both"):
            try:
                if _main_can_s4 and _main_merge_built:
                    _main_src_clips = [src_2x] + [
                        core.std.Interleave([_shift_backward(src_clip, _k), _shift_backward(src_clip, _k)])
                        for _k in (1, 2)
                    ]
                    _main_ya_clips = [core.std.Interleave([det_y, det_y])] + [
                        core.std.Interleave([_shift_backward(det_y, _k), _shift_backward(det_y, _k)])
                        for _k in (1, 2)
                    ]
                    _main_yb_clips = [
                        core.std.Interleave([_shift_forward(det_y, _k), _shift_forward(det_y, _k)])
                        for _k in (1, 2, 3)
                    ]
                    _main_anchor_2x = core.std.AssumeFPS(
                        core.akarin.Select(clip_src=_main_src_clips, prop_src=[meta_2x], expr=_main_a_expr),
                        fpsnum=out_fps.numerator,
                        fpsden=out_fps.denominator,
                    )
                    _main_ya = core.akarin.Select(clip_src=_main_ya_clips, prop_src=[meta_2x], expr=_main_a_expr)
                    _main_yb = core.akarin.Select(clip_src=_main_yb_clips, prop_src=[meta_2x], expr=_main_b_expr)
                    rife_2x_yuv = _lock_pair(
                        rife_2x_yuv,
                        _main_anchor_2x,
                        _main_ya,
                        _main_yb,
                        interleave_1x=False,
                        measure_lk=_measure_lk,
                        fade_gate=meta_2x,
                    )
                else:
                    rife_2x_yuv = _lock_pair(
                        rife_2x_yuv,
                        src_2x,
                        det_y,
                        _shift_forward(det_y, 1),
                        interleave_1x=True,
                        measure_lk=_measure_lk,
                        fade_gate=meta_2x,
                    )
                _main_locked = True
            except Exception:
                _log("StaticLock(main) FAILED, continuing unlocked:\n" + traceback.format_exc())
        if static_active and StaticLockMode in ("static", "both"):
            try:
                _stat_src_clips = [src_2x] + [
                    core.std.Interleave([_shift_backward(src_clip, k), _shift_backward(src_clip, k)]) for k in _oft_a_range[1:]
                ]
                _stat_ya_clips = [core.std.Interleave([det_y, det_y])] + [
                    core.std.Interleave([_shift_backward(det_y, k), _shift_backward(det_y, k)]) for k in _oft_a_range[1:]
                ]
                _stat_yb_clips = [
                    core.std.Interleave([_shift_forward(det_y, k), _shift_forward(det_y, k)]) for k in _oft_b_range
                ]
                _stat_anchor_2x = core.std.AssumeFPS(
                    core.akarin.Select(clip_src=_stat_src_clips, prop_src=[meta_2x], expr="x.RifeMergeAOft"),
                    fpsnum=out_fps.numerator,
                    fpsden=out_fps.denominator,
                )
                _stat_ya = core.akarin.Select(clip_src=_stat_ya_clips, prop_src=[meta_2x], expr="x.RifeMergeAOft")
                _stat_yb = core.akarin.Select(clip_src=_stat_yb_clips, prop_src=[meta_2x], expr="x.RifeMergeBOft")
                merge_yuv = _lock_pair(
                    merge_yuv,
                    _stat_anchor_2x,
                    _stat_ya,
                    _stat_yb,
                    interleave_1x=False,
                    measure_lk=_measure_lk,
                    fade_gate=meta_2x,
                )
                _stat_locked = True
            except Exception:
                _log("StaticLock(static) FAILED, continuing unlocked:\n" + traceback.format_exc())
        _log(f"static lock active: mode={StaticLockMode} strict={StaticLockStrict} tol={StaticLockTol} edge={StaticLockEdge} chroma={StaticLockChroma} panUnlock={LockUnlockOnPan} dissolve/boil bypass=on")

    # --- InkKeep: thin-ink contrast conservation on the NeoRIFE static lane (v16.74: static lane only, cheaper graph) ---
    # Why static only: the Main lane carries the fast-motion frames that already cost the most GPU (1080p inference), and InkKeep's
    # per-frame CPU chain (~20 ms) landed exactly on those frames. Thin-line fade is the slow/medium-motion problem the static lane serves.
    if float(InkKeepStrength) > 0.0 and static_active:
        try:
            _ik_str = max(0.0, min(2.0, float(InkKeepStrength)))
            _ik_w = max(64, (src_w // 2 // 2) * 2)
            _ik_h = max(36, (src_h // 2 // 2) * 2)
            _ik_floor = float(16 << max(0, src_clip.format.bits_per_sample - 8))  # limited-range black; ink is never pushed below it
            _ik_r = max(4, int(round(_ik_w * 32.0 / 960.0)))    # local energy window radius (half-res px)
            _ik_mr = max(2, int(round(_ik_w * 12.0 / 960.0)))   # motion-proximity radius for the line-change mask
            _ik_dead = 0.03     # ignore energy deficits below 3% (static scenes stay bit-identical)
            _ik_cap = 0.60      # max extra line depth (x1.6)
            _ik_gate = 0.004    # frame-level: skip the full-res pass unless the MEAN extra depth over the frame reaches this (~0.7% of the frame at full gain)

            def _ik_energy(gray_clip):
                _h = core.resize.Bilinear(gray_clip, width=_ik_w, height=_ik_h, format=vs.GRAYS)
                _c = core.std.Minimum(core.std.Maximum(_h))        # 3x3 closing at half-res (~lines up to 4px at 1080p)
                return core.akarin.Expr([_c, _h], "x y -")          # black top-hat = thin dark lines

            _ik_es = _ik_energy(det_y)
            _ik_dis = (
                ("x.ExactDissolveEff 0 =" if _guard_on else "x.ExactDissolve 0 =") if ExactDissolveMerge else "1"
            )
            # Eligible: not a cut / exact dissolve / pan, and NOT a simple duplicate pair (IsDup with A=n, B=n+1 => A==B, nothing to conserve).
            # Hold slots (A/B offsets > 0) stay eligible even when their own pair is a duplicate.
            _ik_elig = f"x.NotCut 1 = {_ik_dis} * x.IsPanHold 0 = * x.IsDup 0 = x.RifeMergeAOft x.RifeMergeBOft + 0 > + 0 > *"

            _ik_ea = core.akarin.Select(
                clip_src=[core.std.Interleave([_ik_es, _ik_es])] + [
                    core.std.Interleave([_shift_backward(_ik_es, k), _shift_backward(_ik_es, k)]) for k in _oft_a_range[1:]
                ],
                prop_src=[meta_2x],
                expr="x.RifeMergeAOft",
            )
            _ik_eb = core.akarin.Select(
                clip_src=[
                    core.std.Interleave([_shift_forward(_ik_es, k), _shift_forward(_ik_es, k)]) for k in _oft_b_range
                ],
                prop_src=[meta_2x],
                expr="x.RifeMergeBOft",
            )
            # Reference energy (1-t)*EA + t*EB. v16.74: a Select over std.Merge nodes (frames built only when selected) instead of
            # ~33 resident constant 960x540 float BlankClips (~68 MB, plus an allocation the first time each timestep appears).
            _ik_er = core.akarin.Select(
                clip_src=[core.std.Merge(_ik_ea, _ik_eb, weight=[float(_t)]) for _t in timesteps],
                prop_src=[meta_2x],
                expr="x.RifeMergeMaskIdx",
            )
            _ik_mk = core.std.BoxBlur(
                core.akarin.Expr([_ik_ea, _ik_eb], "x y - abs 0.015 > 1 0 ?"), hradius=_ik_mr, vradius=_ik_mr
            )

            def _ink_keep(interp_clip, er_clip, mk_clip):
                _y10 = core.std.ShufflePlanes(interp_clip, 0, vs.GRAY)
                _ei = _ik_energy(_y10)
                _bi = core.std.BoxBlur(_ei, hradius=_ik_r, vradius=_ik_r)
                _br = core.std.BoxBlur(er_clip, hradius=_ik_r, vradius=_ik_r)
                _gi = core.akarin.Expr(
                    [_bi, _br, mk_clip],
                    f"y x 0.0005 max / 1 - {_ik_dead:.4f} - 0 max {_ik_cap:.4f} min z 10 * 1 min * {_ik_str:.4f} *",
                )
                _st = core.std.PlaneStats(_gi, prop="IK")
                _zero = core.std.SetFrameProps(interp_clip, IKAverage=0.0)
                _eval = core.akarin.PropExpr(clips=[interp_clip, _st], dict=lambda: dict(IKAverage="y.IKAverage"))
                _probe = core.akarin.Select(clip_src=[_zero, _eval], prop_src=[meta_2x], expr=_ik_elig)
                _clos = core.std.Minimum(core.std.Minimum(core.std.Maximum(core.std.Maximum(_y10))))  # 5x5 closing
                # half-float gain map (4 MB instead of 8 MB per active frame; gain <= 0.6 so fp16 precision is ample)
                _gfull = core.resize.Bilinear(_gi, width=_y10.width, height=_y10.height, format=vs.GRAYH)
                _yn = core.akarin.Expr([_y10, _clos, _gfull], f"x z y x - * - {_ik_floor:.1f} max x min")
                if interp_clip.format.color_family == vs.YUV:
                    _fixed = core.std.ShufflePlanes([_yn, interp_clip, interp_clip], [0, 1, 2], vs.YUV)
                else:
                    _fixed = _yn
                _fixed = core.std.CopyFrameProps(_fixed, interp_clip)
                return core.akarin.Select(
                    clip_src=[interp_clip, _fixed], prop_src=[_probe], expr=f"x.IKAverage {_ik_gate:.4f} >"
                )

            merge_yuv = _ink_keep(merge_yuv, _ik_er, _ik_mk)
            _log(f"InkKeep active (static lane only): strength={_ik_str} half-res={_ik_w}x{_ik_h} window={_ik_r} cap=x{1.0 + _ik_cap:.2f} deadband={_ik_dead} gate(mean)={_ik_gate}")
        except Exception:
            _log("InkKeep FAILED, continuing without it:\n" + traceback.format_exc())

    _src_diag_2x = core.std.SetFrameProps(src_2x, LKAverage=0.0) if _measure_lk else src_2x
    _main_mux = rife_2x_yuv if (not _measure_lk or _main_locked) else core.std.SetFrameProps(rife_2x_yuv, LKAverage=0.0)
    _stat_mux = merge_yuv if (not _measure_lk or _stat_locked) else core.std.SetFrameProps(merge_yuv, LKAverage=0.0)

    merge_prev_yuv = _src_diag_2x
    if h21 or h31 or h32:
        merge_prev_yuv = core.std.AssumeFPS(
            _shift_backward(_stat_mux, 1), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
        )
    merge_next1_yuv = merge_next2_yuv = _src_diag_2x
    if OrbitStepCadence:
        merge_next1_yuv = core.std.AssumeFPS(
            _shift_forward(_stat_mux, 1), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
        )
        merge_next2_yuv = core.std.AssumeFPS(
            _shift_forward(_stat_mux, 2), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
        )

    select_clips = [_src_diag_2x, _main_mux, _stat_mux, merge_prev_yuv, merge_next1_yuv, merge_next2_yuv]
    if ExactDissolveMerge:
        _dissolve_mid_1x = core.std.Merge(src_clip, _shift_forward(src_clip, 1), weight=0.5)
        _dissolve_2x = core.std.AssumeFPS(
            core.std.Interleave([src_clip, _dissolve_mid_1x]), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
        )
        _dissolve_mux = core.std.SetFrameProps(_dissolve_2x, LKAverage=0.0) if _measure_lk else _dissolve_2x
        select_clips.append(_dissolve_mux)

    out_clip = core.akarin.Select(
        clip_src=select_clips,
        prop_src=[meta_2x],
        expr="x.RifePick",
    )
    out_clip = core.std.AssumeFPS(out_clip, fpsnum=out_fps.numerator, fpsden=out_fps.denominator)

    # --- v16.65/16.66 Ghost Probe (unchanged score/gate) + fill-core snap (no rim grow) ---
    _ghost_diag_active = False
    if GhostProbe:
        try:
            _g_snap_str = max(0.0, min(1.0, float(GhostSnapStrength)))
            _g_gate_on = bool(GhostGate)
            _g_gate_hi = max(0.05, min(0.98, float(GhostGateHi)))
            _g_gate_lo = max(0.02, min(_g_gate_hi, float(GhostGateLo)))
            _g_snap_max_cov = max(0.05, min(1.0, float(GhostSnapMaxCov)))
            _g_snap_fill_hold = max(0.35, min(0.92, float(GhostSnapFillHold)))
            _g_snap_min_cov = max(0.0, min(0.05, float(GhostSnapMinCov)))
            _gs_mind = max(0.04, min(0.60, float(GhostSnapMinDiff)))
            _gs_mindev = max(0.0, min(0.40, float(GhostSnapMinDev)))
            _gs_frac = max(0.0, min(1.0, float(GhostSnapDevFrac)))
            _gs_core = max(0.40, min(0.98, float(GhostSnapCore)))
            _g_core_w = max(_g_snap_str, max(0.0, min(1.0, float(GhostSnapCoreStrength))))
            _g_ov_alpha = max(0.05, min(0.90, float(GhostOverlayAlpha)))
            # cs==1 within 8% of |A-B| of the timestep blend; cs==0 by 24%. Midpoint is intentionally not consulted.
            _gs_plat = 0.08
            _gs_ramp = 0.16
            _g_probe_main = bool(GhostProbeMain)
            _g_lane_x = "x.RifePick 1 = x.RifePick 2 = + 0 >" if _g_probe_main else "x.RifePick 2 ="
            _g_lane_y = "y.RifePick 1 = y.RifePick 2 = + 0 >" if _g_probe_main else "y.RifePick 2 ="
            _g_lane_c = "c.RifePick 1 = c.RifePick 2 = + 0 >" if _g_probe_main else "c.RifePick 2 ="
            _gw = _exp_w if (_g_snap_str > 0.0 or GhostOverlay) else min(256, _exp_w)
            _gh = _exp_h if (_g_snap_str > 0.0 or GhostOverlay) else min(144, _exp_h)
            _g_rgb = bool(src_clip.format.num_planes >= 3)
            if _g_rgb:
                _g_mat = matrix_name if src_clip.format.color_family == vs.YUV else None
                _g_src_p = _resize_clip(src_clip, _gw, _gh, vs.RGBS, "Bilinear", matrix_in_s=_g_mat)
                _gi_lo = _resize_clip(out_clip, _gw, _gh, vs.RGBS, "Bilinear", matrix_in_s=_g_mat)
                _gt_clips = [core.std.BlankClip(_g_src_p, format=vs.RGBS, color=[t, t, t], length=target_len) for t in timesteps]
            else:
                _g_src_p = core.resize.Bilinear(det_y, width=_gw, height=_gh, format=vs.GRAYS)
                _gi_lo = core.resize.Bilinear(core.std.ShufflePlanes(out_clip, 0, vs.GRAY), width=_gw, height=_gh, format=vs.GRAYS)
                _gt_clips = [core.std.BlankClip(_g_src_p, format=vs.GRAYS, color=t, length=target_len) for t in timesteps]
            _ga_lo_clips = [core.std.Interleave([_g_src_p, _g_src_p])] + [
                core.std.Interleave([_shift_backward(_g_src_p, k), _shift_backward(_g_src_p, k)]) for k in _oft_a_range[1:]
            ]
            _gb_lo_clips = [
                core.std.Interleave([_shift_forward(_g_src_p, k), _shift_forward(_g_src_p, k)]) for k in _oft_b_range
            ]
            _main_multi_active = bool(_main_can_s4 and _main_merge_built)
            _ga_expr = f"x.RifePick 2 = x.RifeMergeAOft {_main_a_expr if _main_multi_active else '0'} ?"
            _gb_expr = f"x.RifePick 2 = x.RifeMergeBOft {_main_b_expr if _main_multi_active else '0'} ?"
            _gt_expr = f"x.RifePick 1 = {_main_mask_expr if _main_multi_active else '0'} x.RifeMergeMaskIdx ?"
            _ga_lo = core.akarin.Select(clip_src=_ga_lo_clips, prop_src=[meta_2x], expr=_ga_expr)
            _gb_lo = core.akarin.Select(clip_src=_gb_lo_clips, prop_src=[meta_2x], expr=_gb_expr)
            _gt_lo = core.akarin.Select(clip_src=_gt_clips, prop_src=[meta_2x], expr=_gt_expr)
            _g_plat = min(0.16, 0.5 * float(GhostBlendRatio))
            _g_ramp = max(0.05, float(GhostBlendRatio) - _g_plat)
            _g_raw_expr = (
                f"y z - abs dab! "
                f"y 1 a - * z a * + bl! "
                f"x y - abs x z - abs min mdev! "
                f"x bl@ - abs x y z + 0.5 * - abs min col! "
                f"1 col@ dab@ {_g_plat:.6f} * - dab@ {_g_ramp:.6f} * 0.001 max / - 0 max 1 min cs! "
                f"dab@ {float(GhostMinDiff):.6f} > mdev@ {float(GhostMinDev):.6f} dab@ 0.12 * min > * cs@ * 0 max 1 min"
            )
            _g_raw_p = core.akarin.Expr(clips=[_gi_lo, _ga_lo, _gb_lo, _gt_lo], expr=_g_raw_expr)
            _g_ab_bin_p = core.akarin.Expr(clips=[_ga_lo, _gb_lo], expr="x y - abs 0.050000 > 1 0 ?")
            if _g_rgb:
                _g_raw = core.akarin.Expr(
                    clips=[
                        core.std.ShufflePlanes(_g_raw_p, 0, vs.GRAY),
                        core.std.ShufflePlanes(_g_raw_p, 1, vs.GRAY),
                        core.std.ShufflePlanes(_g_raw_p, 2, vs.GRAY),
                    ],
                    expr="x y max z max",
                )
                _g_ab_bin = core.akarin.Expr(
                    clips=[
                        core.std.ShufflePlanes(_g_ab_bin_p, 0, vs.GRAY),
                        core.std.ShufflePlanes(_g_ab_bin_p, 1, vs.GRAY),
                        core.std.ShufflePlanes(_g_ab_bin_p, 2, vs.GRAY),
                    ],
                    expr="x y max z max",
                )
            else:
                _g_raw = _g_raw_p
                _g_ab_bin = _g_ab_bin_p
            _g_blob = core.std.BoxBlur(_g_raw, hradius=2, vradius=2)
            _g_blob_grow = core.std.Maximum(_g_blob)
            _g_mask_lo = core.std.BoxBlur(
                core.akarin.Expr(
                    clips=[_g_blob_grow],
                    expr=f"x {float(GhostPatchMin):.6f} - 0.250000 / 0 max 1 min",
                ),
                hradius=1,
                vradius=1,
            )
            # Snap mask is NOT _g_mask_lo. That mask is BoxBlur + Maximum of a soft score, so a 1px
            # antialiased rim of a clean warp becomes a band, and MaskedMerge(0.75) paints the nearer
            # keyframe over the limb (double outline). Snap instead requires a hard timestep-blend
            # core that fills a 5x5. No Maximum. Probe/Gate keep _g_mask_lo so GhostScore is unchanged.
            _g_snap_expr = (
                f"y z - abs dab! "
                f"a 1 a - min tspan! "
                f"y 1 a - * z a * + bl! "
                f"x y - abs x z - abs min mdev! "
                f"x bl@ - abs colt! "
                f"1 colt@ dab@ {_gs_plat:.6f} * - dab@ {_gs_ramp:.6f} * 0.001 max / - 0 max 1 min cs! "
                f"dab@ {_gs_mind:.6f} > "
                f"mdev@ {_gs_mindev:.6f} dab@ tspan@ * {_gs_frac:.6f} * max >= "
                f"* "
                f"cs@ {_gs_core:.6f} >= "
                f"* "
            )
            _g_snap_p = core.akarin.Expr(clips=[_gi_lo, _ga_lo, _gb_lo, _gt_lo], expr=_g_snap_expr)
            if _g_rgb:
                _g_snap_hard = core.akarin.Expr(
                    clips=[
                        core.std.ShufflePlanes(_g_snap_p, 0, vs.GRAY),
                        core.std.ShufflePlanes(_g_snap_p, 1, vs.GRAY),
                        core.std.ShufflePlanes(_g_snap_p, 2, vs.GRAY),
                    ],
                    expr="x y max z max",
                )
            else:
                _g_snap_hard = _g_snap_p
            _g_snap_dense = core.std.BoxBlur(_g_snap_hard, hradius=2, vradius=2)
            _g_snap_bin = core.akarin.Expr([_g_snap_dense], f"x {_g_snap_fill_hold:.6f} >= 1 0 ?")
            _g_snap_mask = core.std.BoxBlur(_g_snap_bin, hradius=1, vradius=1)
            # v16.73: snap only exists on HoldL>=2 slots, so the whole snap-mask chain (snap Expr, channel max, 5x5/3x3 blurs, PlaneStats)
            # is evaluated only there; other frames read a constant GSAverage=0 (BlankClip takes no frame dependency on the chain).
            _g_snap_stat = core.akarin.Select(
                clip_src=[
                    core.std.SetFrameProps(core.std.BlankClip(_g_snap_mask, length=target_len), GSAverage=0.0),
                    core.std.PlaneStats(_g_snap_mask, prop="GS"),
                ],
                prop_src=[meta_2x],
                expr="x.HoldL 2 >=",
            )
            _g_blob_stat = core.std.PlaneStats(_g_blob, prop="GB")
            _g_mask_stat = core.std.PlaneStats(_g_mask_lo, prop="GM")
            _g_ab_stat = core.std.PlaneStats(_g_ab_bin, prop="GAB")
            _g_zero = core.std.SetFrameProps(out_clip, GhostScore=0.0, GhostPeak=0.0, GhostABCov=0.0, GhostSnapCov=0.0, GhostGate=0)
            # v16.67: GhostPeak is consumed only by HUD/audit/overlay diagnostics (no gate/snap decision reads it), so its PlaneStats is skipped otherwise.
            _g_need_peak = (not _PERF_GHOST_V1667) or bool(DiagHUD or TsukeDebug or AuditPropPassthrough or GhostOverlay)
            if _g_need_peak:
                _g_stats_eval = core.akarin.PropExpr(
                    clips=[out_clip, _g_mask_stat, _g_blob_stat, _g_ab_stat, _g_snap_stat],
                    dict=lambda: dict(
                        GhostScore="y.GMAverage",
                        GhostPeak="z.GBMax",
                        GhostABCov="a.GABAverage",
                        GhostSnapCov="b.GSAverage",
                        GhostGate="0",
                    ),
                )
            else:
                _g_stats_eval = core.akarin.PropExpr(
                    clips=[out_clip, _g_mask_stat, _g_ab_stat, _g_snap_stat],
                    dict=lambda: dict(
                        GhostScore="y.GMAverage",
                        GhostPeak="0.0",
                        GhostABCov="z.GABAverage",
                        GhostSnapCov="a.GSAverage",
                        GhostGate="0",
                    ),
                )
            out_clip = core.akarin.Select(
                clip_src=[_g_zero, _g_stats_eval],
                prop_src=[meta_2x],
                expr=_g_lane_x,
            )
            if _g_gate_on:
                _gp1 = _shift_backward(out_clip, 1)
                _gp2 = _shift_backward(out_clip, 2)
                _gp3 = _shift_backward(out_clip, 3)
                _gp4 = _shift_backward(out_clip, 4)
                _g_dis_guard = (
                    ("c.ExactDissolveEff 0 =" if _guard_on else "c.ExactDissolve 0 =")
                    if ExactDissolveMerge else "1"
                )
                _g_prev_hi = (
                    f"y.GhostScore {_g_gate_hi:.6f} >= "
                    f"z.GhostScore {_g_gate_hi:.6f} >= max "
                    f"a.GhostScore {_g_gate_hi:.6f} >= max "
                    f"b.GhostScore {_g_gate_hi:.6f} >= max"
                )
                _g_gate_expr = (
                    f"{_g_lane_c} {_g_dis_guard} * "
                    f"1 c.IsPanHold - * x.GhostABCov 0.450000 <= * "
                    f"x.GhostScore {_g_gate_hi:.6f} >= "
                    f"{_g_prev_hi} x.GhostScore {_g_gate_lo:.6f} >= * + 0 > * 1 0 ?"
                )
                _g_gate_pre = out_clip
                out_clip = core.akarin.PropExpr(
                    clips=[out_clip, _gp1, _gp2, _gp3, _gp4, meta_2x],
                    dict=lambda: dict(GhostGate=_g_gate_expr),
                )
                if _PERF_GHOST_V1667:
                    # v16.67: on ineligible lanes the v16.66 gate expression multiplies by lane_c == 0 and always yields GhostGate=0,
                    # which is already the value carried by _g_zero. Select keeps those frames from requesting out_clip[n-1..n-4].
                    out_clip = core.akarin.Select(
                        clip_src=[_g_gate_pre, out_clip],
                        prop_src=[meta_2x],
                        expr=_g_lane_x,
                    )
            if _g_gate_on or _g_snap_str > 0.0 or GhostOverlay:
                _ga_full_clips = [src_2x] + [
                    core.std.Interleave([_shift_backward(src_clip, k), _shift_backward(src_clip, k)]) for k in _oft_a_range[1:]
                ]
                _gb_full_clips = [
                    core.std.Interleave([_shift_forward(src_clip, k), _shift_forward(src_clip, k)]) for k in _oft_b_range
                ]
                _ga_full = core.akarin.Select(clip_src=_ga_full_clips, prop_src=[meta_2x], expr=_ga_expr)
                _gb_full = core.akarin.Select(clip_src=_gb_full_clips, prop_src=[meta_2x], expr=_gb_expr)
                _g_anchor_expr = (
                    f"x.RifeMergeMaskIdx {_t2_remap_idxs[2]} = 0 x.GhostT 0.5 <= 1 0 ? ?"
                    if _t2_remap_idxs is not None else "x.GhostT 0.5 <= 1 0 ?"
                )
                _g_snap_anchor = core.akarin.Select(clip_src=[_gb_full, _ga_full], prop_src=[meta_2x], expr=_g_anchor_expr)
                _g_gate_props = dict(
                    GhostScore="y.GhostScore",
                    GhostPeak="y.GhostPeak",
                    GhostABCov="y.GhostABCov",
                    GhostSnapCov="1.0",
                    GhostGate="1",
                )
                if _measure_lk:
                    _g_gate_props["LKAverage"] = "0.0"
                _g_gated = core.akarin.PropExpr(
                    clips=[_g_snap_anchor, out_clip],
                    dict=lambda _d=_g_gate_props: _d,
                )
                _g_snapped = out_clip
                if _g_snap_str > 0.0 or GhostOverlay:
                    _g_bits = src_clip.format.bits_per_sample
                    _g_peak = (1 << _g_bits) - 1
                    _g_blank_y = core.std.BlankClip(det_y, length=target_len)
                    # v16.76b weight map at probe res (x = feathered 0..1 snap mask: ~1/3 one cell outside the core, ~2/3 one cell inside, 1.0 from two cells inside):
                    #   base = x * GhostSnapStrength                       -> EXACTLY the v16.75 map (no growth outside the detected core; v16.76 first cut doubled the outer ring and pasted keyframe over clean pixels)
                    #   boost = clamp((x-0.8)*5,0,1) * (core - strength)       -> extra weight only >=2 cells deep; 0 when GhostSnapCoreStrength <= GhostSnapStrength
                    # The keyframe is UNWARPED, so more weight = more misalignment against the interpolated neighbours; the knob is opt-in for that reason.
                    _g_snap_w = _g_snap_str if _g_snap_str > 0.0 else 0.75
                    _g_snap_wmap = core.akarin.Expr(
                        [_g_snap_mask],
                        f"x {_g_snap_w:.6f} * x 0.8 - 5 * 0 max 1 min {_g_core_w - _g_snap_w:.6f} * +",
                    )
                    _g_up = core.resize.Bilinear(_g_snap_wmap, width=src_w, height=src_h, format=vs.GRAYS)
                    # (overlay alpha below is driven by the same weight map, so the tint shows the real snap footprint)
                    _g_ov_hi = core.akarin.Expr(
                        clips=[_g_blank_y, _g_up],
                        expr=f"y {1.0 / max(_g_core_w, 0.001):.6f} * 0 max 1 min {_g_ov_alpha:.6f} * {_g_peak} *",
                    )
                    # v16.76: the flat snap weight is gone; the per-pixel weight map is built from the 480x270 mask just above.
                    _g_mask_hi = core.akarin.Expr(
                        clips=[_g_blank_y, _g_up],
                        expr=f"y 0 max 1 min {_g_peak} *",
                    )
                    if _g_snap_str > 0.0:
                        _g_snapped = core.std.MaskedMerge(
                            out_clip, _g_snap_anchor, _g_mask_hi,
                            planes=[0, 1, 2] if src_clip.format.num_planes >= 3 else [0],
                            first_plane=True,
                        )
                    if GhostOverlay:
                        _g_magenta = core.std.BlankClip(
                            out_clip, length=target_len,
                            color=[int(_g_peak * 0.42), int(_g_peak * 0.85), int(_g_peak * 0.95)] if src_clip.format.num_planes >= 3 else int(_g_peak * 0.75),
                        )
                        _g_snapped = core.std.MaskedMerge(_g_snapped, _g_magenta, _g_ov_hi, planes=[0, 1, 2] if src_clip.format.num_planes >= 3 else [0], first_plane=True)
                _g_snap_cond = (
                    f"{_g_lane_y} "
                    f"y.HoldL 2 >= * "
                    f"1 y.IsPanHold - * "
                    + ("y.SWBr 0 = * " if _spw_bridge_on else "")
                    + f"x.GhostGate 0 = * "
                    f"x.GhostSnapCov {_g_snap_min_cov:.6f} > * "
                    f"x.GhostScore {float(GhostMaxArea):.6f} <= * "
                    f"x.GhostABCov {_g_snap_max_cov:.6f} <= *"
                ) if (_g_snap_str > 0.0 or GhostOverlay) else "0"
                out_clip = core.akarin.Select(
                    clip_src=[out_clip, _g_snapped, _g_gated],
                    prop_src=[out_clip, meta_2x],
                    expr=f"x.GhostGate 0 > 2 {_g_snap_cond} 1 0 ? ?",
                )
            out_clip = core.std.AssumeFPS(out_clip, fpsnum=out_fps.numerator, fpsden=out_fps.denominator)
            _ghost_diag_active = True
            _log(
                f"GhostProbe active v16.67 (@{_gw}x{_gh}, lanes={'main+static' if _g_probe_main else 'static-only'}, perf={_PERF_GHOST_V1667}, "
                f"gate={_g_gate_on}[{_g_gate_lo:.2f}..{_g_gate_hi:.2f}], "
                f"snap(rim)={_g_snap_str:.2f} snap(core)={_g_core_w:.2f} fill={_g_snap_fill_hold:.2f}(HoldL>=2 only) core={_gs_core:.2f} "
                f"minDiff={_gs_mind:.2f} minCov={_g_snap_min_cov:.5f} overlay={GhostOverlay})"
            )
        except Exception:
            _ghost_diag_active = False
            out_clip = core.std.SetFrameProps(out_clip, GhostScore=0.0, GhostPeak=0.0, GhostABCov=0.0, GhostSnapCov=0.0, GhostGate=0)
            _log("GhostProbe FAILED, continuing without it:\n" + traceback.format_exc())
    elif DiagHUD and DiagHUDProfile == "exp":
        out_clip = core.std.SetFrameProps(out_clip, GhostScore=0.0, GhostPeak=0.0, GhostABCov=0.0, GhostSnapCov=0.0, GhostGate=0)

    if _crop_on:
        try:
            _pre_crop_out = out_clip
            _full_2x = core.std.AssumeFPS(
                core.std.Interleave([src_full, src_full]), fpsnum=out_fps.numerator, fpsden=out_fps.denominator
            )
            _cl, _ct, _cr, _cb = _crop_vals
            _mid = [out_clip]
            if _cl:
                _mid.insert(0, core.std.Crop(_full_2x, left=0, right=src_full_w - _cl, top=_ct, bottom=_cb))
            if _cr:
                _mid.append(core.std.Crop(_full_2x, left=src_full_w - _cr, right=0, top=_ct, bottom=_cb))
            _band = core.std.StackHorizontal(_mid) if len(_mid) > 1 else out_clip
            _rows = [_band]
            if _ct:
                _rows.insert(0, core.std.Crop(_full_2x, left=0, right=0, top=0, bottom=src_full_h - _ct))
            if _cb:
                _rows.append(core.std.Crop(_full_2x, left=0, right=0, top=src_full_h - _cb, bottom=0))
            out_clip = core.std.StackVertical(_rows) if len(_rows) > 1 else _band
            _restore_props = []
            if _measure_lk:
                _restore_props.append("LKAverage")
            if _ghost_diag_active or (DiagHUD and DiagHUDProfile == "exp"):
                _restore_props.extend(["GhostScore", "GhostPeak", "GhostABCov", "GhostSnapCov", "GhostGate"])
            if _restore_props:
                out_clip = core.std.CopyFrameProps(out_clip, _pre_crop_out, props=_restore_props)
            _log(f"bars restored from source: output {out_clip.width}x{out_clip.height}")
        except Exception:
            _log("bar restore FAILED (output stays cropped to the active area):\n" + traceback.format_exc())

    # --- v16.52 compact diagnostic HUD (<=16 FrameProps; HUD-only bridges are built only on this path) ---
    if DiagHUD and DiagHUDCompact and not TsukeDebug and hasattr(core, "text"):
        try:
            _hc_raw_names = (
                "RawMot",
                "BRMax", "BEMax", "BC1Max", "BC2FwdMax", "BC2PrvMax",
                "BrightNormCand", "BrightCohCand",
                "BrightNormPersistOK", "BrightCohPersistOK",
            )  # owner clip: det_raw
            _hc_nf_names = ("NoiseFloorR",)  # owner clip: det_nf
            _hc_fine_names = (
                "PanShiftPxX", "PanShiftPxY", "PanShiftBest",
                "FinePanDx", "FinePanDy", "PanFgCov",
            )  # owner clip: det_fine
            _hc_out_names = ("LKAverage", "GhostScore", "GhostPeak", "GhostABCov", "GhostSnapCov", "GhostGate")  # already on out_clip
            if DiagHUDProfile == "exp":
                _hc_names = [
                    "RifePick", "HoldL", "IsDup", "RawMot", "IsPanHold", "LKAverage",
                    "PanShiftPxX", "PanShiftPxY", "PanShiftBest",
                    "FinePanDx", "PanFgCov",
                    "GhostScore", "GhostABCov", "GhostSnapCov", "GhostGate", "GhostT",
                ]
                _hud_cap = 16
            elif DiagHUDProfile == "subtle":
                # v16.77 diagnostic-only: everything needed to judge "dup vs subtle motion" on grainy sources (all props already exist on meta_2x/det_raw)
                _hc_names = ["RifePick", "HoldL", "HoldValid", "IsDup", "IsStep"] + (["HoldP", "HoldQ"] if not (_smear_on and SmearRecurVeto) else [])
                if _smear_on and SmearRecurVeto:
                    _hc_names += ["SmearRaw", "SmearRecur"]
                if _smear_on:
                    # base test: SmearMin >= SmearMinBMax AND SmearDM >= SmearMinMidDev AND SmearMin >= SmearIsoRatio*SmearOut;  SmearNC = fraction of cells that are NEW content (differ from both neighbours)
                    _hc_names += ["SmearFrame", "SmearCopy"]
                    if _hammer_active:
                        _hc_names.append("HammerSmear")
                    _hc_names += ["SmearMin", "SmearOut", "SmearDM", "SmearNC"]
                _hud_cap = 14
            elif DiagHUDProfile == "bright":
                _hc_names = [
                    "RifePick", "HoldL", "IsDup", "RawMot", "LKAverage",
                    "BrightNormCand", "BrightCohCand",
                    "BrightNormPersistOK", "BrightCohPersistOK",
                    "BRMax", "BEMax", "BC1Max", "BC2FwdMax", "BC2PrvMax",
                    "NoiseFloorB", "NoiseFloorR",
                ]
                _hud_cap = 16
            elif DiagHUDProfile == "ghost":
                _hc_names = ["RifePick", "GhostT", "HoldL", "RifeMergeAOft", "RifeMergeBOft", "IsPanHold", "UseMain1s", "IsMove", "DDiff", "LKAverage"]
                if tsuke_on:
                    _hc_names += ["TsukeMix"]
                if _spw_on:
                    _hc_names += ["SWVx", "SWR"]
                if _spw_bridge_on:
                    _hc_names += ["SWBr", "SWBrX"]
                _hud_cap = 16
            elif DiagHUDProfile == "swalk":
                _hc_names = ["RifePick", "HoldL", "DDiff", "GhostT"]
                if _spw_on:
                    _hc_names += ["SWR", "SWRm2", "SWRm1", "SWRp1", "SWRp2", "SWRp3", "SWVx", "SWWhy", "SWWhy3", "SlowPanWalk"]
                if _spw_bridge_on:
                    _hc_names += ["SWBr", "SWBrX"]
                _hud_cap = 16
            else:
                _hc_names = ["RifePick", "HoldL", "IsPanHold", "IsDup", "RawMot", "UseMain1s", "IsFast"]
                if _smear_on:
                    _hc_names.append("SmearFrame")
                _hc_names += ["SmearCopy", "ExactDissolve"]
                if _guard_on:
                    _hc_names += ["ExactDissolveEff", "PanEvidence"]
                _hc_names += ["BrightNormPersistOK", "BrightCohPersistOK"]
                _hud_cap = 14
            _hud_props = list(dict.fromkeys(_hc_names))[:_hud_cap]
            _hc_from_raw = [p_ for p_ in _hud_props if p_ in _hc_raw_names]
            _hc_from_nf = [p_ for p_ in _hud_props if p_ in _hc_nf_names]
            _hc_from_fine = [p_ for p_ in _hud_props if p_ in _hc_fine_names]
            _hc_from_meta = [
                p_ for p_ in _hud_props
                if p_ not in _hc_raw_names and p_ not in _hc_nf_names and p_ not in _hc_fine_names and p_ not in _hc_out_names
            ]
            if _hc_from_meta:
                out_clip = core.std.CopyFrameProps(out_clip, meta_2x, props=_hc_from_meta)
            if _hc_from_raw or _hc_from_nf or _hc_from_fine:
                _hc_exprs = {p_: f"x.{p_}" for p_ in _hc_from_raw}
                _hc_exprs.update({p_: f"y.{p_}" for p_ in _hc_from_nf})
                if det_fine is not None:
                    _hc_exprs.update({p_: f"z.{p_}" for p_ in _hc_from_fine})
                    _hc_clips = [det_raw, det_nf, det_fine]
                elif det_shift is not None:
                    _shift_hud_names = ("PanShiftPxX", "PanShiftPxY", "PanShiftBest")
                    _hc_exprs.update({p_: (f"z.{p_}" if p_ in _shift_hud_names else "0.0") for p_ in _hc_from_fine})
                    _hc_clips = [det_raw, det_nf, det_shift]
                else:
                    _hc_exprs.update({p_: "0.0" for p_ in _hc_from_fine})
                    _hc_clips = [det_raw, det_nf]
                _hc_bridge_1x = core.akarin.PropExpr(
                    clips=_hc_clips,
                    dict=lambda _d=_hc_exprs: _d,
                )
                _hc_bridge_2x = core.std.Interleave([_hc_bridge_1x, _hc_bridge_1x])
                out_clip = core.std.CopyFrameProps(out_clip, _hc_bridge_2x, props=_hc_from_raw + _hc_from_nf + _hc_from_fine)
            out_clip = core.text.FrameProps(out_clip, props=_hud_props, alignment=7)
            if hasattr(core.text, "Text"):
                if DiagHUDProfile == "exp":
                    _legend = (
                        f"ADAPTIVE HYBRID v16.77 EXP (#3 det_shift + #4 fill-core snap) | strictLock={StaticLockStrict} | main={_main_impl} static={_static_impl}({stat_wh[0]}x{stat_wh[1]})\n"
                        f"GhostScore=probe (gate {GhostGateLo:.2f}..{GhostGateHi:.2f}) | GhostSnapCov=fill-core mask, NOT score*0.75 | snap={GhostSnapStrength:.2f} rim/{GhostSnapCoreStrength:.2f} core only if SnapCov>0 | fill={max(0.35, min(0.92, float(GhostSnapFillHold))):.2f} (HoldL>=2 only)"
                    )
                elif DiagHUDProfile == "ghost":
                    _legend = (
                        f"ADAPTIVE HYBRID v16.77 GHOST TRIAGE | static={_static_impl}({stat_wh[0]}x{stat_wh[1]}) NeoRIFE={'lanes=' + str(NeoRIFELanes) if UseNeoRIFE else 'off'}\n"
                        "RifePick 0=copy 1=main RIFE(426) 2=static lane 6=exact dissolve | GhostT=t of this slot | HoldL, AOft/BOft: A=F[n-AOft], B=F[n+BOft+1] | IsPanHold, UseMain1s, IsMove=lane routing flags | LKAverage=ink-lock coverage | SWBr/SWBrX=pan bridge applied / pan sum (src px)"
                    )
                elif DiagHUDProfile == "swalk":
                    _legend = (
                        f"ADAPTIVE HYBRID v16.77 SLOWPANWALK | rescue={_spw_on} bridge={_spw_bridge_on} | static={_static_impl}({stat_wh[0]}x{stat_wh[1]})\n"
                        f"SWR=pan-comp residual of pair n->n+1 (hold<={SlowPanWalkHoldMax:.4f}, step pulse x{SlowPanWalkPulseRatio:.2f}) | SWVx/y=pan px/f | SlowPanWalk=0 none | SWRm2..p3 = R at pairs n-2..n+3 | SlowPanWalk 2=2s hold, 31/32=1st/2nd quiet of 3s hold, 41/42/43=quiet pairs of a 4s hold (SlowPanWalkMaxLen=4) | SWWhy3 = same bits for the 3s test (pulses at n-1 and n+2) | SWWhy bits 1:range 2:pulse(n-1) 4:pulse(n+1) 8:SWG x5 16:slow 32:center<=HoldMax 64:TsukeMix=0 (127 = hold) | SWBr=1 bridge applied to this slot, SWBrX = pan sum S (src px) over the A->B intervals | HoldL=hold length when active"
                    )
                elif DiagHUDProfile == "subtle":
                    _legend = (
                        f"ADAPTIVE HYBRID v16.77 SUBTLE-MOTION HUD | static={_static_impl}({stat_wh[0]}x{stat_wh[1]}) | AdaptiveNoiseFloor={AdaptiveNoiseFloor}\n"
                        f"IsDup = (BMax <= EffStatic) and RawMot==0 | EffStatic ~ min(max({StaticThresh:.4f}, 1.40*NoiseFloorB), {NoiseFloorMaxB:.3f}) (clean-SNR lowers it toward {CleanStaticThresh:.4f}; {ActiveStaticThresh:.4f} when a neighbour pair has RawMot) | BMax/RMax=128x72 blurred/unblurred peak diff n->n+1"
                    )
                elif DiagHUDProfile == "bright":
                    _legend = (
                        f"ADAPTIVE HYBRID v16.77 bright+lock HUD | strictLock={StaticLockStrict} | main={_main_impl} static={_static_impl}({stat_wh[0]}x{stat_wh[1]})\n"
                        f"Cand/PersistOK: 0/1 (-1=off) | BC2Fwd/Prv vs BC1Max*{BrightPersistRatio:.2f} | th_coh=max({BrightCohThresh:.3f}, 2.2*NFB, 0.75*NFR)"
                    )
                else:
                    _legend = (
                        f"ADAPTIVE HYBRID v16.77 compact HUD | strictLock={StaticLockStrict} | main={_main_impl} static={_static_impl}({stat_wh[0]}x{stat_wh[1]}) | hold={HoldModelMode}\n"
                        f"BrightNormPersistOK / BrightCohPersistOK: -1 = bright detector unavailable, 0/1 = branch persistence verdict"
                    )
                out_clip = core.text.Text(out_clip, text=_legend, alignment=1)
            _log(f"compact HUD active (profile={DiagHUDProfile}, {len(_hud_props)} props): {_hud_props}")
        except Exception:
            _log("compact HUD overlay FAILED:\n" + traceback.format_exc())

    if (DiagHUD or TsukeDebug) and hasattr(core, "text") and not (DiagHUDCompact and not TsukeDebug):
        try:
            _hud_props = [
                "DiagShot", "DiagCadence", "DiagReject", "DiagGov", "DiagModel",
                "CadenceConf", "ConfMem",
            ]
            if _measure_lk:
                _hud_props.append("LKAverage")
            _hud_props += [
                "ExactDissolve", "HoldL", "HoldP", "HoldK",
                "DDiff", "BMax", "RMax", "PanCov", "RifePick",
                "RifeMergeAOft", "RifeMergeBOft", "RifeMergeMaskIdx",
                "R3_0", "R3_1", "R3_2", "R2_0", "R2_1", "Run3R", "Run3S", "OutputParity", "PopCopy", "SmearCopy",
            ]
            if _pop_on:
                _hud_props = _hud_props + ["PopFrame"]
            if _smear_on:
                _hud_props = _hud_props + ["SmearFrame"]
            if _hammer_active:
                _hud_props = _hud_props + ["HammerSmear"]
            if _guard_on:
                _hud_props = _hud_props + ["ExactDissolveRaw", "ExactDissolveEff", "PanEvidence", "PanRaw", "IsPanHold", "TsukeMix", "LShift"]
            if det_shift is not None and (DiagExport or PanShiftAlways or (_guard_on and PanEvidenceMode in ("shift", "hybrid"))):
                _hud_props = _hud_props + ["PanShiftDrop", "PanShiftCov0"]
            if DiagExport and det_bright is not None:
                _hud_props = [
                    "RifePick", "HoldL", "IsDup", "RawMot",
                    "BrightNormCand", "BrightCohCand", "BrightNormPersistOK", "BrightCohPersistOK",
                    "BRMax", "BEMax", "BC1Max", "BC2FwdMax", "BC2PrvMax", "NoiseFloorB", "NoiseFloorR",
                    "BrightMot",
                ] + _hud_props
            if DiagExport:
                _hud_props = _hud_props + [
                    "RawMot", "NoiseFloorR", "DMAverage", "DMMax", "DCAverage",
                    "KMax_n", "KAvg_n", "KMax_c", "KAvg_c", "IsChg", "IsFade", "LockFade",
                ]
                if det_hi_blk is not None:
                    _hud_props = _hud_props + ["HMax"]
                if det_edge_blk is not None:
                    _hud_props = _hud_props + ["EMax"]
                if det_uv_blk is not None:
                    _hud_props = _hud_props + ["CUVMax"]
                if tsuke_on:
                    _hud_props = _hud_props + ["TP", "TP2", "TP3", "MixStep", "MixDup"]
            if TsukeDebug:
                _hud_props = _hud_props + ["LinPt", "HoldQ", "HoldValid", "NoiseFloorB", "DarkGain", "LockBoil", "PanHoldSeq"]
            if TsukeDebug and tsuke_on:
                _hud_props = _hud_props + [
                    "IsMove", "Q3S", "Q3R", "Q2S", "Q2R", "ForcedR4Why", "RunR4Why", "RunFX",
                    "Run2S", "Run2R", "RunTk", "B2_1", "B3_1", "B3_2",
                    "OddAny", "OddComposite", "OddHold", "OddFallback", "EvenMerge", "EvenOrbit",
                    "TsukeMix", "TsukeHold", "Pan3", "IsPanHold", "IsFlash", "LockFade", "UseMain1s",
                    "IsDup", "IsStep", "IsOrbBig", "IsFast", "NotCut",
                ]
            _hud_props = list(dict.fromkeys(_hud_props))
            if DiagHUDMaxProps > 0 and len(_hud_props) > int(DiagHUDMaxProps):
                _hud_props = _hud_props[:int(DiagHUDMaxProps)]
            _copy_props = [p for p in _hud_props if p != "LKAverage"]
            out_clip = core.std.CopyFrameProps(out_clip, meta_2x, props=_copy_props)
            if "cov" in _limb_diag and "lm" in _limb_diag and (DiagHUDMaxProps <= 0 or len(_hud_props) + 2 <= int(DiagHUDMaxProps)):
                out_clip = core.std.CopyFrameProps(out_clip, _limb_diag["cov"], props=["CAverage"])
                out_clip = core.std.CopyFrameProps(out_clip, _limb_diag["lm"], props=["MAverage"])
                _hud_props = _hud_props + ["CAverage", "MAverage"]
            out_clip = core.text.FrameProps(out_clip, props=_hud_props, alignment=7)
            if DiagHUD and hasattr(core.text, "Text"):
                _legend = (
                    f"ADAPTIVE HYBRID v16.77 | strictLock={StaticLockStrict} | main={_main_impl} static={_static_impl}({stat_wh[0]}x{stat_wh[1]}) | hold={HoldModelMode} | audit={len(_audit_notes)} notes\n"
                    f"Shot: 0=Hold/Cut 1=3sStd 2=Pan 3=Action1s 4=JitterFX | Model: 0=Copy 1=Main 2=Static 3=Merge\n"
                    f"Cad:  0=Copy 1=1sMain 2=2s 3=F5 4=R4 5=S4 6=H2 7=Orbit 8=StatHold 9=Dissolve 10=4s/5s | LK=LockFrac\n"
                    f"Gov:  0=None 1=Budg 2=Tsuke 3=Conf 4=FXCopy 5=Cut 6=MemHold 7=Dissolve"
                )
                out_clip = core.text.Text(out_clip, text=_legend, alignment=1)
            _log(f"wide HUD active ({len(_hud_props)} props, cap={DiagHUDMaxProps}): {_hud_props}")
        except Exception:
            _log("diag/tsuke HUD overlay FAILED:\n" + traceback.format_exc())

    if AuditPropPassthrough:
        _ap_props = [
            "RifePick", "GhostT", "HoldL", "HoldP", "HoldQ", "HoldValid", "RifeMergeAOft", "RifeMergeBOft",
            "DDiff", "BMax", "RMax", "PanCov", "IsPanHold", "UseMain1s", "IsFast", "IsMove", "IsDup", "IsStep", "NotCut",
            "ExactDissolve", "SmearCopy", "TsukeMix", "NoiseFloorB", "DarkGain",
        ]
        if _smear_on:
            _ap_props.append("SmearFrame")
        if _hammer_active:
            _ap_props.append("HammerSmear")
        if _spw_on:
            _ap_props += ["SWR", "SWVx", "SWVy", "SlowPanWalk"]
        if _spw_bridge_on:
            _ap_props += ["SWBr", "SWBrX"]
        if _guard_on:
            _ap_props += ["ExactDissolveEff", "PanEvidence"]
        out_clip = core.std.CopyFrameProps(out_clip, meta_2x, props=_ap_props)

    # Lookahead of the routing chain in SOURCE frames: det needs n+1 (n+5 with SlowPanWalkRescue: hold window +1, S +3 (+4 with SlowPanWalkMaxLen=4), next-frame blur +1),
    # and det_p4 reads det 4 frames further ahead. mpv buffered-frames must exceed this plus the frames in flight (verified: 24 for 9).
    _la_src = ((6 if _spw_use4 else 5) if _spw_on else 1) + 4
    _log(f"routing lookahead ~{_la_src} source frames -> set mpv vapoursynth buffered-frames >= {_la_src + 15} (24 verified clean at 9; other values are formula estimates - benchmark for dropped frames)")
    out_clip = core.std.SetFrameProps(out_clip, _DurationNum=out_fps.denominator, _DurationDen=out_fps.numerator)
    out_clip.set_output()
    _log(
        f"pipeline ready -> {out_clip.width}x{out_clip.height} {out_clip.format.name} "
        f"@ {out_fps.numerator}/{out_fps.denominator} fps | impl main={_main_impl} static={_static_impl} | "
        f"static lane {stat_wh[0]}x{stat_wh[1]} (pad mod{_stat_align}) | hold={HoldModelMode}(K={_hold_k_map}) dissolveMerge={ExactDissolveMerge} | "
        f"adaptive={AdaptiveGov} shots={ShotProfiles} audit={len(_audit_notes)} | limb restraint {'x%.2f' % _eff_limb_restrain if restrain_on else 'off'} | "
        f"tsuke={tsuke_mode if tsuke_on else 'off'} | lock={StaticLockMode}{'+uv' if (StaticLockMode != 'off' and StaticLockChroma) else ''} | hud={DiagHUD}"
    )
except Exception:
    _log("INIT ERROR:\n" + traceback.format_exc())
    raise
