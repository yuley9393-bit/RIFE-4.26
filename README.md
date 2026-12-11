# RIFE 4.26 + RIFE 4.25 Lite Fallback (`24 → 48 fps`)

**Cadence-aware 2× anime interpolation for mpv + VapourSynth.** This edition uses **RIFE v4.26 through `vsmlrt.RIFEMerge` on both inference lanes**. It keeps NeoRTX's dual-lane cadence scheduler, native Akarin expression graph, pan/cel handling, and lineart protection without requiring the separate NeoRIFE 1.5 ONNX model.

The word *hybrid* describes the two-lane processing architecture and its cadence-aware routing. This is the **RIFE-only edition**: both lanes use RIFE-family models rather than NeoRIFE on one lane.

> [!IMPORTANT]
> ## Critical mpv VapourSynth buffering requirement
>
> Use **`buffered-frames=24:concurrent-frames=8`** in the VapourSynth filter options.
>
> ```ini
> vf=vapoursynth="~~/vs/NeoRTX-rife_v4.26-x2-rife_v2.vpy":buffered-frames=24:concurrent-frames=8
> ```
>
> **Do not use the old `buffered-frames=4:concurrent-frames=4` example.** The SlowPanWalk detector/bridge has multi-frame look-ahead. The v16.68-based script comments report that 20 buffered frames dropped frames, while 24 was tested cleanly. The 24/8 setting is the required playback configuration for this build; insufficient buffering can cause crashes or severe frame drops.

---Important (mpv.conf): Set video-sync=display-resample-desync instead of display-resample.

display-resample keeps video strictly locked to the audio clock, so whenever TensorRT and Anime4K hit a heavy scene transition, mpv drops bursts of frames just to catch back up to the audio timestamp. display-resample-desync keeps smooth 48 fps without dumping frames on brief GPU spikes.

## Choose the GPU edition

The project provides two separate `.vpy` variants. Choose the correct file for the GPU and use the Quick Config shipped inside that exact variant.

| Edition | Intended target | Known configuration / guidance |
| :--- | :--- | :--- |
| **6 GB GPU edition** | GPUs with about 6 GB of dedicated VRAM. | Conservative profile tested on an **RTX 3060 Laptop GPU (75 W) + Intel i7-11800H**, alongside Anime4K. The documented profile uses an 832p static-lane height cap and an effective static-lane budget of 47.04 MP/s. |
| **Mid/High-End GPU edition** | GPUs with more compute and memory headroom. | Use the separate Mid/High-End `.vpy` file and retain its own Quick Config values. Do not copy the 6 GB resolution or throughput limits into this edition without testing. |

The 6 GB results are a tested configuration, not a guarantee for every GPU with 6 GB VRAM. TGP/power limits, drivers, CUDA/TensorRT versions, mpv filters, source resolution, and other GPU workloads affect the result. No universal VRAM floor or benchmark figure is claimed here for the Mid/High-End variant; its shipped script is the authority for its settings.

---

## Model selection and automatic fallback

The RIFE-only edition does **not** require `NeoRIFE_v1_5_fp16_nogate.onnx` or a custom `NeoRIFEPath`. The RIFE model selection is performed through `vsmlrt.RIFEMerge` using its model ID.

The v16.68-derived hybrid source uses this configuration:

```python
ModelID = 426          # RIFE v4.26
FallbackModelID = 4251 # RIFE v4.25 Lite
UseNeoRIFE = False     # RIFEMerge on both lanes; no NeoRIFE ONNX inference
```

With `UseNeoRIFE = False`, the script does not resolve or load `NeoRIFEPath`. The Main and Static interpolation helper attempts `RIFEMerge(model=426)` first. If construction raises an exception, it catches the failure and tries `RIFEMerge(model=4251)` as the configured fallback.

**What “automatic model selection” means here:** the script passes model ID `426` to `vsmlrt`; `vsmlrt` maps that model ID to its registered RIFE v4.26 ONNX model location. This is not a scan of arbitrary folders for any file with `426` in its filename. Install the matching RIFE model files in the model directory expected by your `vsmlrt` installation. The `vsmlrt` API defines the RIFE v4.26 model ID as `426` and exposes it through `RIFEMerge`. [vs-mlrt source](https://github.com/AmusementClub/vs-mlrt/blob/master/scripts/vsmlrt.py)

### Fallback scope — read before troubleshooting

- **Static lane:** `RIFEMerge(426)` is attempted first, then `RIFEMerge(4251)` if the primary model node cannot be constructed. If the static lane still cannot be built, the script can retry the lane at progressively lower configured resolutions; it does not silently guarantee success if all attempts fail.
- **Main lane:** the Main `RIFEMerge` path also goes through the `426 → 4251` helper attempts. If that whole Main merge construction fails, the script has an additional `vsmlrt.RIFE(multi=2, model=ModelID)` fallback. In the inspected v16.68 source, that final `RIFE(multi=2)` path uses `ModelID` (426), not `FallbackModelID` (4251).
- A model node being constructible does not prove that the correct ONNX file is installed or that the GPU has enough memory for every source/resolution. Check the `rife_debug.log` output for the model actually built and any fallback warning.

For this RIFE-only edition, the intended configuration is `UseNeoRIFE = False`, `ModelID = 426`, and `FallbackModelID = 4251` (where those settings are present in the selected script). If your distributed RIFE-only `.vpy` has been simplified and no longer exposes `UseNeoRIFE`, follow its own Quick Config instead.

---

## Architecture overview

All per-frame classification, cadence scheduling, routing, and pixel-mask decisions execute in VapourSynth's native filter graph using `akarin.PropExpr`, `akarin.Expr`, `akarin.Select`, and `std.PlaneStats`. The v16.68-derived source contains **zero Python `FrameEval` callbacks**. Python code constructs the graph; frame-by-frame decisions run in the native filters.

### Dual-lane inference

1. **Main lane — approximately 1080p, RIFE 4.26 `RIFEMerge`**
   - Handles full-rate `1s` motion (`frame n → n+1`) and selected higher-motion/special cadence routes.
   - Uses an aspect-fitted `mod64` RGBH canvas with the configured Main resizer.
   - Main lane can fall back through the model sequence described above; if Main `RIFEMerge` construction fails completely, the v16.68 source attempts `RIFE(multi=2, model=ModelID)`.
2. **Static / cadence lane — 832p in the documented 6 GB profile, RIFE `RIFEMerge`**
   - Handles `2s` and `3s` cel holds, longer bridged holds, orbit steps, mixed-cadence Tsuke pans, and selected pan routes.
   - Uses variable model timestep values from the cadence scheduler. RIFEMerge follows the selected timestep directly.
   - Uses Catmull-Rom down/up-scaling and mild luma edge recovery (`StaticEdgeSharpen = 0.10` in the documented profile).

The two lanes are not simply duplicate copies of the same workload. The Main lane is reserved for selected full-rate or special motion; the reduced-resolution Static lane handles the cadence-heavy interpolation schedule.

---

## Cadence schedules

The shipped script's Quick Config is authoritative. The documented schedule options are:

| Knob | Options | Default in the supplied page | Schedule / behavior |
| :--- | :--- | :--- | :--- |
| `Static2s` | `"full"`, `"balanced"`, `"half"`, `"off"` | `"full"` | `full` = 3 merges per draw (`0.25`, `0.5`, `0.75`). |
| `Static3s` | `"F5"`, `"R4"`, `"H2"`, `"off"` | `"F5"` | `F5` = 5 merges/draw (`1/6`, `2/6`, `0.5`, `4/6`, `5/6`); `R4` = 4 steady merges (`0.2`, `0.4`, `0.6`, `0.8`). |
| `TsukeMode` | `"S4"`, `"F5"` | `"S4"` | `S4` = 4 scheduled merges/draw; the endpoint/offset pattern is cadence-aware. |

- **`TsukeParallax = True`** keeps the configured source anchor for Tsuke-pan runs to preserve sawtooth whip-and-ease timing; `False` uses the non-parallax route.
- **Priority-encoded masks** use explicit expression priority so overlapping cadence predicates do not collide.
- **RIFEMerge timestep behavior:** unlike the NeoRIFE static lane, RIFEMerge already uses a linear time parameter. In the v16.68-derived source, `Static2sTRemap` is explicitly ignored when NeoRIFE is not active on the static lane. Do not describe the NeoRIFE screenshot-calibrated remap as active in this RIFE-only edition.

---

## GPU budget governor — 6 GB profile

For the documented 6 GB profile, `StaticRifeMaxH = 832` produces an approximately `1472×832` (`1.225 MP`) padded static-lane canvas.

| Static schedule | Approximate static-lane inference throughput |
| :--- | ---: |
| F(5) | `48.94 MP/s` |
| F(3) | `44.05 MP/s` |
| R(4) / S(4) | `39.15 MP/s` |

With `GpuBudgetMPs = 48.0` and `BudgetHeadroom = 0.98`, the effective static-lane budget is:

```text
48.0 × 0.98 = 47.04 MP/s
```

The budget governor can reduce or phase-govern schedules that exceed the configured static-lane throughput ceiling. Typical documented choices include:

- Tsuke pans → S(4).
- Localized 3s motion → R(4).
- Plain 3s pans → governed steady/duty behavior according to `PlainPan3Mode` in the selected script.
- 2s holds → full F(3), approximately `44.05 MP/s` in the documented geometry.

**Important:** `GpuBudgetMPs` is an inference-throughput estimate for the static lane. It is not a VRAM meter or a hard total-GPU limiter. It does not directly measure allocated VRAM, include every Main-lane inference, or account for unrelated GPU filters such as Anime4K. Validate actual memory use and playback on the target GPU.

The 6 GB script defaults are designed to leave room for a separate Main lane and other GPU work, but the stated MP/s estimate is not a guarantee against every possible workload or driver/runtime combination.

---

## Pan, cadence, and motion handling

### SlowPanWalk

SlowPanWalk detects small foreground character movement while the background follows a slow tracking pan. It uses a 256×144 multi-candidate pan tracker, pan-compensated residuals, and cadence patterns for 2s and 3s holds. When a walk pattern is recognized, the bridge pre-aligns the static-lane input and compensates displacement after interpolation.

This path is enabled in the v16.68-derived configuration and has multi-frame look-ahead. **That look-ahead is why the mpv `buffered-frames=24:concurrent-frames=8` setting is mandatory.** Do not lower it to the old 4/4 example.

### Exact dissolves, pans, and source-frame preservation

- `ExactDissolveMerge` can bypass model interpolation with an exact 0.5 source merge on validated linear dissolves/fades.
- Pan-vs-dissolve evidence helps prevent a moving background from being misclassified as a linear dissolve.
- Smear/impact handling can preserve authored source drawings where interpolation is not appropriate.
- Scene-cut and anti-ping-pong guards protect difficult transitions and isolated drawing changes.

---

## Artifact and lineart protection

- **Per-lane StaticLock** checks stationary ink using endpoint luma similarity, edge strength, and local patch correspondence. Chroma locking can protect U/V under the same mask. It is applied before the final lane mux.
- **LimbRestrain (`0.50` in the documented profile)** adjusts the interpolation timestep for localized limb movement and bypasses in configured pan/cadence cases.
- **InkKeep (`True` in v16.68-derived configuration)** performs thin-ink contrast conservation on the static lane. In the inspected v16.68 source, the runtime condition is `InkKeep` + active static lane; it is not conditional on NeoRIFE being enabled. Therefore it remains in the static-lane path when `UseNeoRIFE = False`, provided the feature is not disabled and the static lane is active.
- **GhostProbe / GhostGate / fill-core GhostSnap** detect severe interpolation collapse and protect against ghost artifacts. The fill-core logic localizes corrections to sufficiently filled collapse regions rather than repainting clean antialiased edges.

These systems have individual guards and thresholds. Do not disable or broadly retune them as a generic performance fix; test difficult scenes after any change.

---

## Requirements

- **mpv** with `vo=gpu-next` and the VapourSynth video filter enabled.
- **VapourSynth** with:
  - `vsmlrt` and a working TensorRT backend (`core.trt` or `core.trt_rtx`, depending on installation).
  - `akarin` (`core.akarin`).
  - `misc` for `misc.SCDetect` (optional/recommended where supported by the script).
- **NVIDIA GPU** with a compatible driver, CUDA, and TensorRT stack for the selected `vsmlrt` backend.
- **RIFE v4.26 ONNX model — required.** Install it using the exact filename and directory expected by `vsmlrt`:

  ```text
  <mpv portable root>/vs-plugins/models/rife/rife_v4.26.onnx
  ```

- **RIFE v4.25 Lite ONNX model — optional fallback.** Install it in the same directory if you want the configured `FallbackModelID = 4251` fallback to be available:

  ```text
  <mpv portable root>/vs-plugins/models/rife/rife_v4.25_lite.onnx
  ```

  The expected directory layout is:

  ```text
  vs-plugins/
  └── models/
      └── rife/
          ├── rife_v4.26.onnx       # Required: ModelID = 426
          └── rife_v4.25_lite.onnx  # Optional: FallbackModelID = 4251
  ```

  Keep the filenames exactly as shown. Do not rename the files to `426.onnx`, `rife426.onnx`, or another variant: `vsmlrt` resolves the selected model ID against its registered model filename and expected `models/rife/` directory. The 4.25 Lite file is optional for normal 4.26 operation, but without it the script cannot use that model as its configured fallback if 4.26 initialization fails.

**No NeoRIFE ONNX model is required for the RIFE-only edition when it is configured with `UseNeoRIFE = False`.**

---

## Quick setup

1. Choose the **6 GB GPU** or **Mid/High-End GPU** `.vpy` edition. Do not mix the settings from the two variants.
2. Install `rife_v4.26.onnx` at `vs-plugins/models/rife/rife_v4.26.onnx`. Optionally install `rife_v4.25_lite.onnx` beside it for the `4251` fallback.
3. Save the selected `.vpy` file in your portable mpv VapourSynth folder, for example `portable_config/vs/`.
4. Add the filter to `mpv.conf` and change the filename to the script you selected:

   ```ini
   vo=gpu-next
   hwdec=no
   vf=vapoursynth="~~/vs/NeoRTX-rife_v4.26-x2-rife_v2.vpy":buffered-frames=24:concurrent-frames=8
   ```

5. Keep `buffered-frames=24:concurrent-frames=8`. Do not substitute `4:4`.
6. On first playback, TensorRT may need to build/cache engine files. Check the script log for the model actually selected and any fallback warnings.
7. Start with the Quick Config shipped in the selected GPU edition. Change one setting at a time and re-test the same difficult scenes.

---

## Tuning notes

- **6 GB edition:** use its shipped 832p static-lane cap, `GpuBudgetMPs = 48.0`, and `BudgetHeadroom = 0.98` as the starting profile documented above. Do not copy those values into the Mid/High-End file without benchmarking.
- **Mid/High-End edition:** use the Quick Config values in that file. Higher GPU capability does not mean every cadence schedule or resolution should automatically be maximized; keep the budget governor and validate actual playback.
- `StaticEdgeSharpen = 0.10` is the documented 832p-to-source luma edge-recovery setting; tune carefully when stacking other sharpening such as Anime4K CAS.
- `TsukeDebug = False` keeps playback free of the diagnostic OSD. Enable it only when inspecting routing and cadence properties.
- Keep `rife_debug.log` available when troubleshooting model initialization or fallback behavior.

---

## Troubleshooting

| Symptom | First checks |
| :--- | :--- |
| mpv/VapourSynth crashes or drops frames | Confirm `buffered-frames=24:concurrent-frames=8`; remove the obsolete 4/4 filter options. |
| RIFE 4.26 node fails to initialize | Confirm the RIFE v4.26 model is installed in the `vsmlrt` model directory expected by your build; inspect `rife_debug.log`. |
| Script reports fallback to 4251 | The primary `RIFEMerge(426)` construction failed; verify v4.26 model availability and TensorRT compatibility. The script then attempts the configured RIFE 4.25 Lite fallback. |
| Main lane reports `RIFE(multi=2)` | The Main `RIFEMerge` build failed through its model attempts; the inspected v16.68 path then attempts `RIFE(multi=2)` with `ModelID` (426). Check the earlier log errors. |
| 6 GB GPU stutters or runs out of memory | Confirm you are using the 6 GB edition, retain its conservative resolution and budget, and close other GPU-heavy workloads during TensorRT engine construction. |
| Static-lane thin outlines lose contrast | Confirm `InkKeep = True` and that the static lane is active. |

---

## Project principle

NeoRTX is cadence-aware interpolation, not a redraw. Preserve authored holds and source drawings, route different motion types deliberately, protect lineart, and spend GPU inference only where it improves the temporal result.

**More correct motion. Fewer hallucinations. Better anime interpolation.**

---

## License and disclaimer

Released under the **MIT License**. Shared as-is for anime-interpolation enthusiasts. Hardware results vary; test the selected edition on your own GPU and source material.
