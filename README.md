# Aligned — On-Device Posture & Breathing Monitor

**[Launch Aligned (Live HTTPS Web App)](https://samizdman.github.io/aligned-posture/)**

**Aligned** is a zero-cost, privacy-first Progressive Web App (PWA) that monitors your posture and breathing alignment while you work using your laptop webcam or a phone propped to the side. It gives gentle real-time feedback when your head drifts forward or your shoulders round, and tracks a scannable, saveable posture score across your entire workday.

---

## Privacy & Where Everything Runs

- **100% client-side in your browser**: There is no backend server, no database, and no user accounts.
- **Zero video or telemetry transmitted**: Camera frames stay strictly inside your browser's local memory. Only static code files and open-source model weights are fetched from public CDNs on initial load.
- **Where each component executes**:
  - **Main Browser Thread**: Webcam capture (`getUserMedia`), MediaPipe 3D pose inference (WebAssembly / WebGL GPU), biomechanical scoring, automatic periodic assessment, passive decision classifier, canvas skeleton rendering, Web Audio chime, Notifications, Vibration, and Chart.js timeline.
  - **Background Web Worker (`depth-worker.js`)**: Optional Depth Anything V2 monocular depth inference runs completely off the main thread on **WebGPU (`fp16`)** (with automatic fallback to **WebAssembly `q8`**) every ~1.4 seconds so the video feed stays smooth.

---

## Models & Open-Source Components

| Component | Model / Library | Source | License | Role |
| :--- | :--- | :--- | :--- | :--- |
| **3D Body & Face Pose Vision** | **MediaPipe Pose Landmarker Lite (`float16`)** | Google MediaPipe (`@mediapipe/tasks-vision@0.10.18` via jsDelivr + `pose_landmarker_lite.task` via Google Cloud Storage) | Apache-2.0 | Real-time 33-point 2D image + 3D world-space (`x, y, z` in meters) body, head, and upper-arm landmark tracking. |
| **Front-Camera Monocular Depth** | **Depth Anything V2 Small** (`onnx-community/depth-anything-v2-small`) | Hugging Face / ONNX Community via `@huggingface/transformers@3.5.1` | Apache-2.0 | Generates a per-pixel inverse depth map (~25–50 MB cached locally in browser) to directly measure how much closer your face is relative to your shoulders from a front laptop camera. |
| **Personalized Decision Classifier** | **Local Vector-Projection Classifier** (custom, in `app.js`) | Built-in JavaScript (no external download) | MIT / Open | Passively learns the boundary between *your* upright posture and *your* forward-head drift across all combined signals (3D depth, eye scale, head height, neck space, and local pixel depth). |
| **Timeline Visualization** | **Chart.js (`4.4.8`)** | jsDelivr CDN | MIT | Renders the interactive, scannable posture timeline across `1m`, `5m`, `15m`, `1h`, and `All` timeframes. |

---

## How Tracking Works (Functional & Technical)

### 1. Automatic Camera-Angle Detection (Front vs. Side)
You never need to tell Aligned whether you are using a front laptop webcam or a phone propped to your side. Every frame, `classifyCameraView()` combines three cues with temporal hysteresis (12 consecutive frames to prevent flicker):
- **Shoulder-width-to-neck-height ratio** (wide in front view, narrow in side profile)
- **3D shoulder yaw angle** from MediaPipe `worldLandmarks` (`atan2(|Δz|, |Δx|)`)
- **Ear visibility asymmetry & nose horizontal offset**

If you move your laptop or phone mid-session, Aligned detects the new angle and adapts automatically.

### 2. Tracked Landmarks & Biomechanical Signals
Aligned uses MediaPipe's 33-landmark pose output (no extra face-mesh download required):

- **Front View (Laptop Webcam)** — tracks **Nose (`0`)**, **Eyes (`2, 5`)**, **Ears (`7, 8`)**, **Mouth (`9, 10`)**, **Shoulders (`11, 12`)**, and **Elbows (`13, 14`)**:
  - **Directional Forward Head**: Fuses 3D nose-to-shoulder `z`-depth (`worldLandmarks`), **eye-to-eye distance relative to shoulder width** (more stable than ears when hair covers ears or you turn slightly), ear-to-shoulder ratio, and **Depth Anything V2** face-vs.-shoulder pixel depth gap. Grading is strictly directional: leaning back gets **zero penalty**, while moving your head forward triggers a steep nonlinear penalty.
  - **Head-Pitch Filtering**: Compares eye height vs. ear and mouth height (`headPitchRatio`) to distinguish *glancing down at your keyboard* from *jutting your chin and neck forward*, reducing false alerts.
  - **Shoulders, Upper Arms & Chest Rounding**: Tracks shoulder tilt, **stress shrugging** (shoulders creeping up toward ears, shrinking `neckSpaceRatio`), and **rounded / caved-in shoulders** (inward elbow pinch and 3D shoulder-to-elbow forward roll) that compress the ribcage and restrict diaphragm breathing.
- **Side View (Phone on Desk)** — tracks **Ear (`7/8`)**, **Shoulder (`11/12`)**, and **Hip (`23/24`)**:
  - **Signed Forward-Head Angle (CVA proxy)**: Measures signed horizontal ear-over-shoulder angle relative to facing direction — forward head drops the score strictly, while resting your head back gets zero penalty.
  - **Thoracic Stack & Airway Space**: Measures forward upper-back rounding (`shoulder → hip`) and estimates ribcage / diaphragm opening.

### 3. Zero-Click Automatic Assessment & Passive Decision Model
Users never have to click a Calibrate button:
- **Automatic Startup Lock (~1.5s)**: As soon as tracking begins with level shoulders, Aligned averages the first ~24 steady frames to set your initial personal baseline.
- **Periodic Re-Assessment (Every 30s)**: Keeps a rolling 45-second window of pose samples. Every 30 seconds, it ranks the window by uprightness and blends the **top 20% tallest, most-stacked frames** into your baseline (`alpha = 0.28`). Even if you slouch most of the time, it anchors to your upright moments rather than learning a slouch.
- **Passive Decision Classifier Training**: During each periodic assessment, if sufficient natural spread exists between your top 20% (upright) and bottom 20% (forward-drifted) frames, Aligned automatically updates a lightweight linear projection vector (`scorePersonalizedModel`) tailored to your camera angle and body proportions.
- **Instant Reposition Adaptation**: If you scoot your chair, shift your desk, or tilt your laptop screen (`posMove > 0.11` or `scaleMove > 0.16`) and settle for ~1.5 seconds, Aligned updates your baseline automatically.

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
