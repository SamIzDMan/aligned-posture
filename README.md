# Aligned — On-Device Posture & Breathing Monitor

**[Launch Aligned (Live HTTPS Web App)](https://samizdman.github.io/aligned-posture/)**

**Aligned** is a zero-cost, privacy-first Progressive Web App (PWA) that monitors your posture while you work using your laptop webcam or a phone propped to the side. It gives gentle real-time feedback when your head drifts forward or your shoulders round, and tracks a scannable, saveable posture score across your entire workday. Chest and neck openness is an estimate from those posture cues, not a breathing measurement.

---

## Privacy & Where Everything Runs

- **100% client-side in your browser**: There is no backend server, no database, and no user accounts.
- **Zero video or telemetry transmitted**: Camera frames stay strictly inside your browser's local memory. Only static code files and open-source model weights are fetched from public CDNs on initial load.
- **Where each component executes**:
  - **Main Browser Thread**: Webcam capture (`getUserMedia`), MediaPipe 3D pose inference (WebAssembly / WebGL GPU), biomechanical scoring, automatic periodic assessment, passive decision classifier, canvas skeleton rendering, Web Audio chime, Notifications, Vibration, and Chart.js timeline.
  - **Background Web Worker (`depth-worker.js`)**: Depth Anything V2 monocular depth inference, **on by default**. It runs off the main thread on **WebGPU (`fp16`)** (with automatic fallback to **WebAssembly `q8`**). The first session downloads the model (~25–50 MB) and the browser caches it.

---

## Models & Open-Source Components

| Component | Model / Library | Source | License | Role |
| :--- | :--- | :--- | :--- | :--- |
| **3D Body & Face Pose Vision** | **MediaPipe Pose Landmarker Lite (`float16`)** | Google MediaPipe (`@mediapipe/tasks-vision@0.10.18` via jsDelivr + `pose_landmarker_lite.task` via Google Cloud Storage) | Apache-2.0 | Real-time 33-point 2D image + 3D world-space (`x, y, z` in meters) body, head, and upper-arm landmark tracking. |
| **Front-Camera Monocular Depth** | **Depth Anything V2 Small** (`onnx-community/depth-anything-v2-small`) | Hugging Face / ONNX Community via `@huggingface/transformers@3.5.1` | Apache-2.0 | On by default. Generates a per-pixel inverse depth map (~25–50 MB cached locally) so front-camera face-vs-shoulder depth can reinforce the pose score. It cannot cancel a pose penalty. |
| **Personalized Decision Classifier** | **Local Vector-Projection Classifier** (custom, in `app.js`) | Built-in JavaScript (no external download) | MIT / Open | Passively learns the boundary between *your* upright posture and *your* forward-head drift across all combined signals (3D depth, eye scale, head height, neck space, and local pixel depth). |
| **Timeline Visualization** | **Chart.js (`4.4.8`)** | jsDelivr CDN | MIT | Renders the interactive, scannable posture timeline across `1m`, `5m`, `15m`, `1h`, and `All` timeframes. |

---

## How Tracking Works (Functional & Technical)

### 1. Automatic Camera-Angle Detection (Front vs. Side)
You never need to tell Aligned whether you are using a front laptop webcam or a phone propped to your side. Every frame, `classifyCameraView()` combines three cues with temporal hysteresis (28 consecutive frames to prevent flicker):
- **Shoulder-width-to-neck-height ratio** in isotropic image space (wide in front view, narrow in side profile)
- **3D shoulder yaw angle** from MediaPipe `worldLandmarks` (`atan2(|Δz|, |Δx|)`)
- **Ear visibility asymmetry & nose horizontal offset**

Image x is scaled by `videoWidth / videoHeight` before angles and that width-to-neck ratio are computed, so 16:9 and 9:16 report the same degrees for the same pose. Degree thresholds are rescaled from the 16:9 normalized-coordinate values they were tuned on (horizontal angles × 9/16, vertical angles × 16/9).

A **Rear camera** control switches `facingMode` between `user` and `environment`. Canvas mirroring and the landmark x-flip apply only to the front camera.

If you move your laptop or phone mid-session, Aligned detects the new angle and adapts automatically. A large aspect change (portrait ↔ landscape) re-seeds the baseline.

### 2. Tracked Landmarks & Biomechanical Signals
Aligned uses MediaPipe's 33-landmark pose output (no extra face-mesh download required):

- **Front View (Laptop Webcam)** — tracks **Nose (`0`)**, **Eyes (`2, 5`)**, **Ears (`7, 8`)**, **Mouth (`9, 10`)**, **Shoulders (`11, 12`)**, and **Elbows (`13, 14`)**:
  - **Directional Forward Head**: Fuses 3D nose-to-shoulder `z`-depth (`worldLandmarks`), **eye-to-eye distance relative to shoulder width** (more stable than ears when hair covers ears or you turn slightly), and ear-to-shoulder ratio. A slouch alert needs agreement between independent signals, or a large sustained change in a reliable one. Thresholds widen with the noise measured during your baseline. Depth Anything V2 (on by default) scores only after a depth baseline has been learned for this user in this position; it never uses a hardcoded gap, and a stale or jittery reading is ignored. The Forward Head label names the signal that actually drove the penalty. Shoulders that stay inside the frame with good visibility count as normal tracking, including near the bottom edge. If the shoulders are truly out of frame, Aligned shows Can't judge instead of a high score.
  - **Head-Pitch Filtering**: Compares eye height vs. ear and mouth height (`headPitchRatio`) to distinguish *glancing down at your keyboard* from *jutting your chin and neck forward*. Brief glances keep a grace window (~9s); sustained chin-down then scores `headPitchPenalty`.
  - **Lateral Head Tilt (roll)**: Prefers the eye line (`2`/`5`) when both eyes are visible, otherwise the ear line (`7`/`8`). Roll is measured relative to the shoulder line and the calibrated `headTiltDeg` baseline, with a ~3° dead zone.
  - **Head-Turn Guard**: Nose offset and eye-span shrinkage detect a turn toward a side monitor. Turned frames halve roll/pitch penalties, pause the downward-pitch timer, and stay out of baseline samples.
  - **Shoulders, Upper Arms & Chest Rounding**: Tracks **signed** shoulder tilt against the signed baseline (static camera roll cancels), **stress shrugging** (shoulders creeping up toward ears, shrinking `neckSpaceRatio`), and **rounded / caved-in shoulders** (inward elbow pinch and 3D shoulder-to-elbow forward roll).
  - **Front-view face drawing**: Head outline centered from the ear midpoint and eye line, sized from ear distance and eye-to-mouth height, and tilted with head roll, nose dot, one dot per visible eye joined to the nose, and the nose-to-shoulder line. Ear landmarks still drive scoring and head size, but ear dots and ear-to-nose lines are not drawn. Nose-to-eye lines carry the teal/orange/red roll color. Skeleton Only also keeps the faint dashed baseline head-size oval and the pitch bar. Side view stays the existing ear–shoulder–hip figure.
- **Side View (Phone on Desk)** — tracks **Ear (`7/8`)**, **Shoulder (`11/12`)**, and **Hip (`23/24`)**:
  - **Signed Forward-Head Angle (CVA proxy)**: Measures the signed ear-over-shoulder angle from vertical, in true degrees, relative to facing direction — forward head drops the score strictly, while resting your head back gets zero penalty. Labels show the live angle and the baseline.
  - **Thoracic Stack & Chest/Neck Openness (est.)**: Measures forward upper-back rounding (`shoulder → hip`). The third signal estimates chest and neck openness from that stack. It is not a diaphragm or airflow measurement.

### 3. Zero-Click Automatic Assessment & Passive Decision Model
Tracking starts with no required taps. Two optional controls sit on the monitor: **Recalibrate** (one shot, from the most upright frames) and **Lock baseline** (stops ongoing adaptation). The same lock is the Auto-recalibration switch in Settings.
- **Automatic Startup Lock (~1.5s)**: As soon as tracking begins with level shoulders, Aligned keeps the first ~24 steady frames and seeds the baseline from the **median** of those frames, and records the measured noise of the forward-head signals.
- **Periodic Re-Assessment (Every 30s)**: Keeps a rolling 45-second window of pose samples. Every 30 seconds, it blends the median of frames that still look like the current sitting pose. Frames that already look like a forward-head slouch are left out, so a gradual slouch cannot become the new "100".
- **Passive Decision Classifier Training**: The personalized model trains only when weaker frames actually show forward-head drift relative to the shoulders. The model can reinforce a penalty that pose signals already support. It cannot create a slouch alert by itself.
- **Reposition Adaptation**: A chair, distance, or laptop-lid move is recognized when the head and shoulders translate or scale together while the head stays stacked over the shoulders. Aligned then shows an **Adjusting** state, takes a full new baseline, and discards old-position history and the personalized model. Isolated bad frames are ignored. A lean-in or slouch that changes the head relative to the shoulders is still scored as posture. If a move is ambiguous, the baseline stays put and **Recalibrate** is highlighted. **Lock baseline** keeps the current reference and asks you to recalibrate after a real move.

### 4. On-Device Alerts & Saveable Timeline
- **Alerts (all on by default)**: Gentle two-tone Web Audio chime, OS Browser Notifications (for working in other tabs), and mobile haptic vibration, with adjustable **Grace Delay** and **Sensitivity**.
- **Scannable, Saveable Timeline**: Retains up to 12 hours of second-by-second session history with **1m / 5m / 15m / 1h / All** timeframes, a back-and-forth scrubber (`‹ / ›` and range slider), **Save / Load JSON** session snapshots, and full **CSV** download.

---

## Project Structure

- `index.html` — App shell, PWA metadata, and semantic layout
- `base.css` & `style.css` — Design tokens, light/dark themes, and responsive layout
- `app.js` — MediaPipe Pose integration, angle classifier, biomechanical scoring, periodic auto-assessment, passive decision model, alerts, and scannable timeline
- `depth-worker.js` — Background Web Worker running `onnx-community/depth-anything-v2-small` on WebGPU/WASM
- `manifest.json`, `sw.js`, `icon.svg`, `icon-192.png`, `icon-512.png` — Installable PWA support. Each path (`/`, `/dev/`, `/pr-<n>/`) registers its own service worker and cache.
- `.github/workflows/pages.yml` — Publishes production, dev, and pull-request previews

## Running Locally

Serve the folder over any local static HTTP server (required for ES modules & camera access):
```bash
npx serve .
```

Synthetic scoring checks (these do not prove real-camera accuracy):
```bash
node tests/synthetic-posture.mjs
```

## Previews and releases

GitHub Pages replaces the whole site on every deploy, so each run publishes all three stages together:

| Stage | URL | Source |
| --- | --- | --- |
| Production | https://samizdman.github.io/aligned-posture/ | Latest `v*` tag. Until the first tag exists, this is `main`. |
| Dev | https://samizdman.github.io/aligned-posture/dev/ | `main` |
| Pull request | https://samizdman.github.io/aligned-posture/pr-1/ | That open pull request from this repository |

Closing a pull request drops its `/pr-<number>/` path on the next deploy. Only pull requests opened in this repository are published. Asset, worker, and manifest URLs are relative, and each path keeps its own service-worker cache.

**One-time setup:** Settings → Pages → Build and deployment → Source: **GitHub Actions**. If a Pages run already failed before that switch, re-run **Pages** from the Actions tab.

**Flow**

1. Open a pull request. The workflow comments with `https://samizdman.github.io/aligned-posture/pr-<number>/`.
2. Merge into `main`. That updates [dev](https://samizdman.github.io/aligned-posture/dev/). Production stays on the current release.
3. Promote production by pushing a version tag (`git tag v1.0.0 && git push origin v1.0.0`) or by publishing a GitHub Release for that tag.
4. Roll back from the Actions tab: run **Pages** on `main` and set `prod_ref` to an older tag, such as `v1.0.0`. Leave `prod_ref` empty to publish the latest `v*` tag. The next push, pull request, or release publishes the latest tag again.

Pull requests, tag pushes, and releases start **Pages refresh**, which deploys from `main`. That matches the Pages environment, which accepts deploys from `main`. A push to `main`, or a manual **Pages** run on `main`, publishes directly.
