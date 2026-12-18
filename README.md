# Aligned — On-Device Posture & Breathing Monitor

**[Launch Aligned (Live HTTPS Web App)](https://samizdman.github.io/aligned-posture/)**

**Aligned** is a zero-cost, privacy-first web app that watches your posture while you work using your laptop webcam or a phone propped to the side, gives gentle real-time feedback when your head drifts forward or your shoulders round, and tracks a posture & breathing score across your session.

## Privacy Guarantee
- **100% on-device**: All pose estimation and optional depth estimation run locally inside your browser (WebAssembly / WebGPU).
- **Zero video uploaded**: No frames, landmarks, or analytics ever leave your device. There is no backend server.

## Key Features
- **Automatic Camera-Angle Detection**: Automatically detects Front (laptop webcam) vs. Side (phone on desk) and adapts if you move your camera.
- **Zero-Click Automatic Assessment**: Silently assesses your baseline ~1.5s after starting and periodically re-assesses every 30s using your natural upright moments, plus adapts automatically if you shift your chair or laptop.
- **Directional Forward-Head Tracking**: Strictly grades forward-head posture (using 3D pose landmarks, eye-to-eye scale, head-pitch filtering, and optional local Depth Anything V2) while giving zero penalty for leaning back.
- **Shoulders, Upper Arms & Breathing Space**: Tracks uneven shoulders, stress shrugging, and rounded/caved-in shoulders that restrict ribcage expansion.
- **Installable PWA**: Tap **Add to Home Screen** on iOS, Android, or desktop browsers to launch full-screen.

## Running Locally
Serve the folder over any local static HTTP server (required for ES modules & camera access):
```bash
npx serve .
```
