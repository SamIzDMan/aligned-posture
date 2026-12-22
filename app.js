/* app.js — Aligned: Auto-Adaptive Posture & Breathing Monitor with Personalized Decision Model & Local Depth */
import { exportShareCardPng, exportReportPdf, exportSessionExcel } from './export.js';

const MEDIAPIPE_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';
const MEDIAPIPE_WASM =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

const RING_CIRCUMFERENCE = 2 * Math.PI * 50; // 314.16

// Degree and ratio thresholds below were tuned on normalized MediaPipe x/y
// (x/width, y/height) at 16:9. Angles are now computed in isotropic image
// space (x * videoWidth/videoHeight). Scale factors convert those tuned
// numbers into true degrees so a 16:9 laptop keeps the same sensitivity:
//   horizontal angles (shoulder tilt, atan2(dy, dx)) shrink by 9/16
//   vertical angles (forward head & torso, atan2(dx, dy)) grow by 16/9
//   y / horizontal-span ratios (noseElev, neck space) shrink by 9/16
const TUNED_ASPECT = 16 / 9;
const HORIZ_DEG_SCALE = 9 / 16;
const VERT_DEG_SCALE = 16 / 9;

const SHOULDER_LEVEL_DEG = 8 * HORIZ_DEG_SCALE; // 4.5° true
const SHOULDER_TILT_DEADZONE_DEG = 3 * HORIZ_DEG_SCALE; // 1.6875° true
const SHOULDER_TILT_PENALTY_PER_DEG = 2.4 / HORIZ_DEG_SCALE; // 4.266… per true °

const SIDE_FWD_BASE_DEG = 7 * VERT_DEG_SCALE; // 12.444…° true
const SIDE_TORSO_BASE_DEG = 4 * VERT_DEG_SCALE; // 7.111…° true
const FH_EXCESS_START_DEG = 2 * VERT_DEG_SCALE; // 3.556…°
const FH_EXCESS_OFFSET_DEG = 1.5 * VERT_DEG_SCALE; // 2.667…°
const FH_LINEAR_PER_DEG = 3.8 / VERT_DEG_SCALE; // 2.1375
const FH_QUAD_PER_DEG2 = 0.08 / (VERT_DEG_SCALE * VERT_DEG_SCALE); // 0.02531
const FH_STACKED_DEG = 2.5 * VERT_DEG_SCALE; // 4.444…°
const FH_BACK_MARGIN_DEG = 3 * VERT_DEG_SCALE; // 5.333…°

const TORSO_EXCESS_START_DEG = 3.5 * VERT_DEG_SCALE; // 6.222…°
const TORSO_EXCESS_OFFSET_DEG = 2.5 * VERT_DEG_SCALE; // 4.444…°
const TORSO_LINEAR_PER_DEG = 2.4 / VERT_DEG_SCALE; // 1.35
const TORSO_STACKED_DEG = 4 * VERT_DEG_SCALE; // 7.111…°
const TORSO_RECLINE_DEG = -3 * VERT_DEG_SCALE; // -5.333…°
const SIDE_VEC_DEG_NORM = 15 * VERT_DEG_SCALE; // 26.667

const PLANE_NOSE_ELEV_BASE = 0.72 * HORIZ_DEG_SCALE; // 0.405
const PLANE_NECK_SPACE_BASE = 0.76 * HORIZ_DEG_SCALE; // 0.4275
const PLANE_SHOULDER_WIDTH_BASE = 0.34 * VERT_DEG_SCALE; // 0.6044
const VIEW_WIDTH_CENTER = 1.02 * TUNED_ASPECT; // 1.8133
const VIEW_WIDTH_SPAN = 0.52 * TUNED_ASPECT; // 0.9244
const UPRIGHT_NOSE_WEIGHT = 2.0 * TUNED_ASPECT; // 3.556
const UPRIGHT_NECK_WEIGHT = 1.4 * TUNED_ASPECT; // 2.489

const EYE_VIS_MIN = 0.35;
const HEAD_ROLL_DEADZONE_DEG = 3;
const HEAD_ROLL_PER_DEG = 3;
const HEAD_ROLL_CAP = 20;
const PITCH_GLANCE_MS = 9000;
const PITCH_PENALTY_START = 0.12;
const PITCH_PENALTY_PER = 60;
const PITCH_PENALTY_CAP = 30;
const YAW_NOSE_OFFSET = 0.45;
const YAW_EYE_SPAN_SHRINK = 0.15;

// All state is strictly in-memory (no localStorage/sessionStorage/indexedDB)
const state = {
  theme: 'light',
  modePreference: 'auto', // 'auto' | 'front' | 'side'
  activeView: 'front',
  facingLabel: 'Front',
  viewConfidence: 0,
  pendingView: null,
  pendingFrames: 0,

  source: 'idle', // 'idle' | 'camera' | 'demo'
  paused: false,
  skeletonOnly: false,
  demoPreset: 'workday',

  // Pose engine
  poseLandmarker: null,
  modelLoading: false,
  stream: null,
  rafId: null,
  lastVideoTime: -1,
  lastSampleTime: 0,

  // Optional local Depth Anything V2 Web Worker (on by default — ~25–50 MB)
  depthEnabled: true,
  cameraFacing: 'user', // 'user' | 'environment'
  depthWorker: null,
  depthReady: false,
  depthBusy: false,
  lastDepthAt: 0,
  latestDepthGap: null, // positive = face closer than shoulders
  lastDepthResultAt: 0,
  depthSmoothGap: null,
  depthBaselineSamples: [],

  // Zero-click automatic posture assessment & passive decision model
  baseline: {
    front: null,
    side: null,
  },
  decisionModel: {
    front: null, // { uprightVec, forwardVec, normSq }
    side: null,
  },

  // Automatic startup & periodic (every 30s) background assessment
  autoAdapt: true,
  pendingRecalibrate: false,
  tunedAspect: null,
  initAssessSamples: { front: [], side: [] },
  rollingHistory: { front: [], side: [] },
  lastHistoryPushAt: 0,
  lastPeriodicAssessAt: 0,
  assessmentCount: 0,
  lastAnchor: null, // { shMidX, shMidY, shoulderWidth, noseX, noseY, eyeSpan }
  shiftSamples: [],
  shiftMisses: 0,
  positionAdjusting: false,
  lowConfidence: false,
  cantJudge: false,
  shoulderTrackLevel: 'ok',
  shoulderTrackPending: null,
  shoulderTrackHold: 0,
  headOutlineSmooth: null,
  suggestRecalibrate: false,
  cueSince: { z: null, ratio: null, depth: null },
  downwardPitchSince: null,

  // Live metrics (EMA-smoothed), calm UI pacing, off-screen auto-pause & primary-person lock
  smoothedLm: null,
  smoothedWorldLm: null,
  lastUiUpdateAt: 0,
  isAway: false,
  lastPersonSeenAt: 0,
  awaySinceAt: 0,
  returnFrames: 0,
  primarySubject: null, // { cx, cy, scale }
  liveScore: null,
  postureState: 'idle',
  primaryIssue: '',
  signals: [
    { name: 'Forward Head', pct: 0, label: '--' },
    { name: 'Head Elevation', pct: 0, label: '--' },
    { name: 'Shoulder Level', pct: 0, label: '--' },
  ],

  // Alerting (all enabled by default)
  alerts: {
    audio: true,
    notif: true,
    vibrate: true,
    graceSec: 6,
    cooldownSec: 20,
    sensitivity: 2, // 1=Gentle, 2=Balanced, 3=Strict
  },
  slouchStreakSec: 0,
  lastAlertAt: 0,
  activeEpisode: null,

  // Session analytics
  activeSeconds: 0,
  alignedSeconds: 0,
  scoreSum: 0,
  scoreCount: 0,
  alertCount: 0,
  recoverySamples: [],
  episodes: [],
  timelineLabels: [],
  timelineScores: [],
  history: [], // Full timestamped session history: { ts, score, issue, view, forwardPct, shoulderPct }
  timelineTimeframe: '60', // '60' | '300' | '900' | '3600' | 'all'
  timelineLive: true,
  timelineEndIdx: 0,
};

// DOM References
const $ = (id) => document.getElementById(id);
const dom = {
  themeToggleBtn: $('theme-toggle-btn'),
  themeIcon: $('theme-icon'),
  settingsToggleBtn: $('settings-toggle-btn'),
  settingsCloseBtn: $('settings-close-btn'),
  settingsDrawer: $('settings-drawer'),
  settingsBackdrop: $('settings-backdrop'),
  monitorCard: $('monitor-card'),
  stageModeTitle: $('stage-mode-title'),
  detectedViewBadge: $('detected-view-badge'),
  privacyBlurBtn: $('privacy-blur-btn'),
  resetSessionBtn: $('reset-session-btn'),
  recalibrateBtn: $('recalibrate-btn'),
  lockBaselineBtn: $('lock-baseline-btn'),
  cameraFacingBtn: $('camera-facing-btn'),
  video: $('camera-video'),
  canvas: $('stage-canvas'),
  stageEmpty: $('stage-empty'),
  startCameraBtn: $('start-camera-btn'),
  startDemoBtn: $('start-demo-btn'),
  pauseBtn: $('pause-btn'),
  stopBtn: $('stop-btn'),
  hudDot: $('hud-dot'),
  hudStatusText: $('hud-status-text'),
  hudCalibChip: $('hud-calib-chip'),
  stageCueBanner: $('stage-cue-banner'),
  stageCueText: $('stage-cue-text'),
  stageCueTimer: $('stage-cue-timer'),
  fpsReadout: $('fps-readout'),
  demoStrip: $('demo-strip'),
  viewMethodTag: $('view-method-tag'),
  scoreRingArc: $('score-ring-arc'),
  liveScoreNum: $('live-score-num'),
  liveScoreHeadline: $('live-score-headline'),
  liveScoreTip: $('live-score-tip'),
  sig1Name: $('sig1-name'),
  sig1Val: $('sig1-val'),
  sig1Bar: $('sig1-bar'),
  sig2Name: $('sig2-name'),
  sig2Val: $('sig2-val'),
  sig2Bar: $('sig2-bar'),
  sig3Name: $('sig3-name'),
  sig3Val: $('sig3-val'),
  sig3Bar: $('sig3-bar'),
  kpiStateBadge: $('kpi-state-badge'),
  kpiAvgScore: $('kpi-avg-score'),
  kpiScoreSub: $('kpi-score-sub'),
  kpiAlignedPct: $('kpi-aligned-pct'),
  kpiAlignedTime: $('kpi-aligned-time'),
  kpiAlertCount: $('kpi-alert-count'),
  kpiRecoverySub: $('kpi-recovery-sub'),
  kpiBreathingStatus: $('kpi-breathing-status'),
  kpiBreathingSub: $('kpi-breathing-sub'),
  toggleAutoAdapt: $('toggle-autoadapt'),
  toggleDepth: $('toggle-depth'),
  depthStatusDesc: $('depth-status-desc'),
  toggleAudio: $('toggle-audio'),
  toggleNotif: $('toggle-notif'),
  toggleVibrate: $('toggle-vibrate'),
  graceSlider: $('grace-slider'),
  graceVal: $('grace-val'),
  sensitivitySlider: $('sensitivity-slider'),
  sensitivityVal: $('sensitivity-val'),
  testAlertBtn: $('test-alert-btn'),
  exportCsvBtn: $('export-csv-btn'),
  saveSessionBtn: $('save-session-btn'),
  loadSessionBtn: $('load-session-btn'),
  loadSessionInput: $('load-session-input'),
  exportMenuBtn: $('export-menu-btn'),
  exportMenu: $('export-menu'),
  exportCardBtn: $('export-card-btn'),
  exportPdfBtn: $('export-pdf-btn'),
  exportXlsxBtn: $('export-xlsx-btn'),
  timelineScrubber: $('timeline-scrubber'),
  timelinePrevBtn: $('timeline-prev-btn'),
  timelineNextBtn: $('timeline-next-btn'),
  timelineLiveBtn: $('timeline-live-btn'),
  timelineRangeLabel: $('timeline-range-label'),
  episodeLogBody: $('episode-log-body'),
  timelineCanvas: $('timeline-chart'),
  toast: $('toast'),
};

const ctx = dom.canvas.getContext('2d');
const depthOffscreen = document.createElement('canvas');
depthOffscreen.width = 256;
depthOffscreen.height = 160;
const depthOffCtx = depthOffscreen.getContext('2d', { willReadFrequently: true });

let timelineChart = null;
let audioCtx = null;
let toastTimer = null;

// --- Utilities ---
function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function median(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function madSigma(values) {
  if (values.length < 4) return null;
  const mid = median(values);
  const mad = median(values.map((v) => Math.abs(v - mid)));
  return mad == null ? null : mad * 1.4826;
}

function showToast(msg) {
  dom.toast.textContent = msg;
  dom.toast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    dom.toast.classList.remove('visible');
  }, 3000);
}

function formatDuration(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${String(rem).padStart(2, '0')}s`;
}

function formatClock(date) {
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function getCssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// --- Web Audio Gentle Chime ---
function playGentleChime() {
  try {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) return;
    if (!audioCtx) audioCtx = new AudioContextClass();
    if (audioCtx.state === 'suspended') audioCtx.resume();

    const now = audioCtx.currentTime;
    const notes = [523.25, 659.25];
    notes.forEach((freq, idx) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now + idx * 0.14);
      gain.gain.setValueAtTime(0.0001, now + idx * 0.14);
      gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.14 + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.14 + 0.45);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now + idx * 0.14);
      osc.stop(now + idx * 0.14 + 0.5);
    });
  } catch {
    // Ignore audio block before user gesture
  }
}

function triggerPostureAlert(reason, isTest = false) {
  if (!isTest) {
    state.alertCount += 1;
    state.lastAlertAt = performance.now();
  }

  dom.monitorCard.classList.add('alert-pulse');
  setTimeout(() => dom.monitorCard.classList.remove('alert-pulse'), 1800);

  if (state.alerts.audio) playGentleChime();

  if (state.alerts.vibrate && typeof navigator.vibrate === 'function') {
    try {
      navigator.vibrate([120, 70, 120]);
    } catch {
      // Ignore unsupported environments
    }
  }

  if (state.alerts.notif && 'Notification' in window && Notification.permission === 'granted') {
    try {
      new Notification('Aligned — Posture Check', {
        body: isTest
          ? 'Test alert: gently draw your head back over your shoulders.'
          : `${reason || 'Forward head detected'} — stack ears over shoulders and open chest.`,
        silent: true,
      });
    } catch {
      // Ignore sandboxed restrictions
    }
  }

  if (isTest) {
    showToast('Test alert triggered (visual pulse + enabled cues)');
  }
}

// --- Optional Local Depth Worker (Depth Anything V2 Small) ---
function initDepthWorker() {
  if (state.depthWorker) return;
  try {
    state.depthWorker = new Worker('./depth-worker.js', { type: 'module' });
    state.depthWorker.onmessage = (e) => {
      const msg = e.data || {};
      if (msg.type === 'progress') {
        dom.depthStatusDesc.textContent = msg.message;
      } else if (msg.type === 'status') {
        dom.depthStatusDesc.textContent = msg.message;
        if (msg.status === 'ready') {
          state.depthReady = true;
          showToast(msg.message);
          updateViewBadges();
        } else if (msg.status === 'error') {
          state.depthReady = false;
          state.depthEnabled = false;
          dom.toggleDepth.checked = false;
          showToast(msg.message);
        }
      } else if (msg.type === 'depthResult') {
        state.depthBusy = false;
        ingestDepthGap(msg.depthGap, performance.now());
      } else if (msg.type === 'depthSkip') {
        state.depthBusy = false;
      }
    };
    state.depthWorker.postMessage({ type: 'init' });
  } catch {
    state.depthEnabled = false;
    dom.toggleDepth.checked = false;
    dom.depthStatusDesc.textContent = 'Web Worker unavailable in this browser';
  }
}

function maybeRunDepthEstimate(nowMs, lm) {
  if (
    !state.depthEnabled ||
    !state.depthReady ||
    state.depthBusy ||
    state.source !== 'camera' ||
    state.activeView !== 'front' ||
    dom.video.readyState < 2
  ) {
    return;
  }
  // Run once every 2.2 seconds off the main thread so video frame pacing stays silky smooth
  if (nowMs - state.lastDepthAt < 2200) return;
  if (!lm[0] || !lm[11] || !lm[12]) return;

  state.lastDepthAt = nowMs;
  state.depthBusy = true;

  depthOffCtx.drawImage(dom.video, 0, 0, depthOffscreen.width, depthOffscreen.height);
  const img = depthOffCtx.getImageData(0, 0, depthOffscreen.width, depthOffscreen.height);

  state.depthWorker.postMessage(
    {
      type: 'estimate',
      imageData: img.data.buffer,
      width: depthOffscreen.width,
      height: depthOffscreen.height,
      points: {
        nose: { x: lm[0].x, y: lm[0].y },
        lSh: { x: lm[11].x, y: lm[11].y },
        rSh: { x: lm[12].x, y: lm[12].y },
      },
    },
    [img.data.buffer]
  );
}

function ingestDepthGap(gap, nowMs) {
  if (gap === null || gap === undefined || !Number.isFinite(gap)) return;
  state.latestDepthGap = gap;
  state.lastDepthResultAt = nowMs;
  if (state.depthSmoothGap === null) state.depthSmoothGap = gap;
  else state.depthSmoothGap = state.depthSmoothGap * 0.7 + gap * 0.3;
}

function currentDepthGap(nowMs) {
  if (!state.depthEnabled || !state.depthReady) return null;
  if (state.depthSmoothGap === null || !state.lastDepthResultAt) return null;
  if (nowMs - state.lastDepthResultAt > 4500) return null;
  return state.depthSmoothGap;
}

function shoulderOutsideFrame(pt) {
  return !pt || pt.x < 0 || pt.x > 1 || pt.y < 0 || pt.y > 1;
}

function rawShoulderTrackLevel(lm) {
  const lSh = lm?.[11];
  const rSh = lm?.[12];
  if (!lSh || !rSh) return 'cant';
  const vis = Math.min(lSh.visibility ?? 0.9, rSh.visibility ?? 0.9);
  const lOut = shoulderOutsideFrame(lSh);
  const rOut = shoulderOutsideFrame(rSh);
  if (vis < 0.35 || (lOut && rOut)) return 'cant';
  if (vis < 0.55 || lOut || rOut) return 'partial';
  return 'ok';
}

function shoulderTrackingQuality(lm) {
  const raw = rawShoulderTrackLevel(lm);
  if (state.shoulderTrackLevel === raw) {
    state.shoulderTrackPending = null;
    state.shoulderTrackHold = 0;
  } else if (state.shoulderTrackPending === raw) {
    state.shoulderTrackHold += 1;
    if (state.shoulderTrackHold >= 8) {
      state.shoulderTrackLevel = raw;
      state.shoulderTrackPending = null;
      state.shoulderTrackHold = 0;
    }
  } else {
    state.shoulderTrackPending = raw;
    state.shoulderTrackHold = 1;
  }
  const level = state.shoulderTrackLevel;
  if (level === 'cant') {
    return { level, low: true, cantJudge: true, reason: "Can't judge — shoulders are out of frame" };
  }
  if (level === 'partial') {
    return { level, low: true, cantJudge: false, reason: 'Shoulder tracking is partly reduced' };
  }
  return { level: 'ok', low: false, cantJudge: false, reason: '' };
}

function computeHeadOutline(lm, prev = state.headOutlineSmooth) {
  if (!lm?.[0] || !lm[7] || !lm[8]) return prev;
  const lEye = lm[2];
  const rEye = lm[5];
  const lEar = lm[7];
  const rEar = lm[8];
  const lMouth = lm[9];
  const rMouth = lm[10];
  const eyesOk =
    lEye &&
    rEye &&
    (lEye.visibility ?? 0.6) > EYE_VIS_MIN &&
    (rEye.visibility ?? 0.6) > EYE_VIS_MIN;
  const tiltA = eyesOk ? lEye : lEar;
  const tiltB = eyesOk ? rEye : rEar;
  const rotation = Math.atan2(tiltB.y - tiltA.y, tiltB.x - tiltA.x);
  const eyeMid = eyesOk
    ? { x: (lEye.x + rEye.x) / 2, y: (lEye.y + rEye.y) / 2 }
    : { x: (lEar.x + rEar.x) / 2, y: (lEar.y + rEar.y) / 2 };
  const mouthMid =
    lMouth && rMouth
      ? { x: (lMouth.x + rMouth.x) / 2, y: (lMouth.y + rMouth.y) / 2 }
      : { x: lm[0].x, y: lm[0].y + Math.hypot(eyeMid.x - lm[0].x, eyeMid.y - lm[0].y) };
  const eyeDist = eyesOk ? Math.hypot(rEye.x - lEye.x, rEye.y - lEye.y) : 0;
  const sideX = Math.cos(rotation);
  const sideY = Math.sin(rotation);
  const earReliable = (ear, other) => {
    if (!ear || (ear.visibility ?? 0.9) < 0.5) return false;
    if (!other || !eyesOk) return true;
    const dist = Math.hypot(ear.x - eyeMid.x, ear.y - eyeMid.y);
    const otherDist = Math.hypot(other.x - eyeMid.x, other.y - eyeMid.y);
    return dist >= otherDist * 0.55;
  };
  const lEarOk = earReliable(lEar, rEar);
  const rEarOk = earReliable(rEar, lEar);
  // A hidden or badly placed ear must not pull the center toward the nose.
  let leftEar = lEar;
  let rightEar = rEar;
  if (lEarOk !== rEarOk && eyesOk) {
    const span = Math.max(eyeDist * 1.75, Math.hypot(rEar.x - lEar.x, rEar.y - lEar.y) * 0.72);
    if (rEarOk) leftEar = { x: rEar.x - sideX * span, y: rEar.y - sideY * span, visibility: 0.4 };
    else rightEar = { x: lEar.x + sideX * span, y: lEar.y + sideY * span, visibility: 0.4 };
  }
  const earMid = { x: (leftEar.x + rightEar.x) / 2, y: (leftEar.y + rightEar.y) / 2 };
  const earDist = Math.hypot(rightEar.x - leftEar.x, rightEar.y - leftEar.y);
  const eyeMouth = Math.max(earDist * 0.28, Math.hypot(mouthMid.x - eyeMid.x, mouthMid.y - eyeMid.y));
  const downX = mouthMid.x - eyeMid.x;
  const downY = mouthMid.y - eyeMid.y;
  const downLen = Math.max(1e-6, Math.hypot(downX, downY));
  const ux = downX / downLen;
  const uy = downY / downLen;
  // Crown and chin set the vertical span. The center is midway between them,
  // then shifted onto the ear midpoint so a turn does not follow the nose.
  const crown = { x: eyeMid.x - ux * eyeMouth * 2.0, y: eyeMid.y - uy * eyeMouth * 2.0 };
  const chin = { x: mouthMid.x + ux * eyeMouth * 0.82, y: mouthMid.y + uy * eyeMouth * 0.82 };
  let cx = (crown.x + chin.x) / 2;
  let cy = (crown.y + chin.y) / 2;
  // When the head turns, the skull extends away from the nose.
  const noseOff = (earMid.x - lm[0].x) * sideX + (earMid.y - lm[0].y) * sideY;
  const back = Math.max(-earDist * 0.12, Math.min(earDist * 0.12, noseOff * 0.7));
  const lateral = (earMid.x - cx) * sideX + (earMid.y - cy) * sideY + back;
  cx += sideX * lateral;
  cy += sideY * lateral;
  let rx = Math.max(earDist * 0.68, (prev?.rx || 0) * 0.94);
  let ry = Math.max(
    Math.hypot(crown.x - cx, crown.y - cy),
    Math.hypot(chin.x - cx, chin.y - cy),
    rx * 1.28,
    (prev?.ry || 0) * 0.94
  );
  ry = Math.min(Math.max(ry, rx * 1.22), rx * 1.6);

  const next = { cx, cy, rx, ry, rotation };
  if (!prev) return next;
  const mix = (a, b) => a * 0.72 + b * 0.28;
  return {
    cx: mix(prev.cx, next.cx),
    cy: mix(prev.cy, next.cy),
    rx: mix(prev.rx, next.rx),
    ry: mix(prev.ry, next.ry),
    rotation: mix(prev.rotation, next.rotation),
  };
}

// --- Chart.js Timeline ---
function initChart() {
  if (typeof window.Chart === 'undefined') return;
  const primary = getCssVar('--color-primary') || '#236556';
  const muted = getCssVar('--color-text-muted') || '#5b635e';
  const divider = getCssVar('--color-divider') || '#e4e1d9';

  timelineChart = new window.Chart(dom.timelineCanvas, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        {
          label: 'Posture Score',
          data: [],
          borderColor: primary,
          backgroundColor: `${primary}1f`,
          borderWidth: 2.2,
          fill: true,
          tension: 0.35,
          pointRadius: 0,
          pointHoverRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 180 },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctxItem) => `Score: ${Math.round(ctxItem.parsed.y)} / 100`,
          },
        },
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: {
            color: muted,
            maxTicksLimit: 6,
            font: { family: 'Satoshi, sans-serif', size: 11 },
          },
        },
        y: {
          min: 0,
          max: 100,
          grid: { color: divider },
          ticks: {
            color: muted,
            stepSize: 25,
            font: { family: 'Satoshi, sans-serif', size: 11 },
          },
        },
      },
    },
  });
}

function updateChartTheme() {
  if (!timelineChart) return;
  const primary = getCssVar('--color-primary');
  const muted = getCssVar('--color-text-muted');
  const divider = getCssVar('--color-divider');
  timelineChart.data.datasets[0].borderColor = primary;
  timelineChart.data.datasets[0].backgroundColor = `${primary}22`;
  timelineChart.options.scales.x.ticks.color = muted;
  timelineChart.options.scales.y.ticks.color = muted;
  timelineChart.options.scales.y.grid.color = divider;
  timelineChart.update('none');
}

function pushTimelinePoint(score) {
  const entry = {
    ts: Date.now(),
    score: Math.round(score),
    issue: state.primaryIssue || 'Aligned',
    view: state.facingLabel || state.activeView,
    forwardPct: Math.round(state.signals[0]?.pct ?? 100),
    shoulderPct: Math.round(state.signals[2]?.pct ?? 100),
  };
  state.history.push(entry);
  if (state.history.length > 43200) {
    state.history.shift();
  }
  if (state.timelineLive) {
    state.timelineEndIdx = state.history.length - 1;
    if (dom.timelineScrubber) dom.timelineScrubber.value = '1000';
  }
  renderTimelineWindow();
}

function renderTimelineWindow() {
  if (!timelineChart) return;
  const hist = state.history;
  if (hist.length === 0) {
    timelineChart.data.labels = [];
    timelineChart.data.datasets[0].data = [];
    timelineChart.update('none');
    if (dom.timelineRangeLabel) dom.timelineRangeLabel.textContent = 'Live';
    return;
  }

  let startIdx = 0;
  let endIdx = hist.length - 1;

  if (state.timelineTimeframe !== 'all') {
    const winSec = Number(state.timelineTimeframe) || 60;
    const endPos = state.timelineLive ? hist.length - 1 : clamp(state.timelineEndIdx, 0, hist.length - 1);
    const endTs = hist[endPos].ts;
    const minTs = endTs - winSec * 1000;
    endIdx = endPos;
    startIdx = endPos;
    while (startIdx > 0 && hist[startIdx - 1].ts >= minTs) {
      startIdx--;
    }
  }

  const slice = hist.slice(startIdx, endIdx + 1);
  // Downsample/average smoothly if slice exceeds 120 points so chart stays fast & clean
  const maxPts = 120;
  const bucketSize = Math.max(1, Math.ceil(slice.length / maxPts));
  const labels = [];
  const scores = [];

  for (let i = 0; i < slice.length; i += bucketSize) {
    const chunk = slice.slice(i, i + bucketSize);
    const avgScore = chunk.reduce((s, p) => s + p.score, 0) / chunk.length;
    labels.push(formatClock(new Date(chunk[chunk.length - 1].ts)));
    scores.push(Math.round(avgScore));
  }

  timelineChart.data.labels = labels;
  timelineChart.data.datasets[0].data = scores;
  timelineChart.update('none');

  if (dom.timelineRangeLabel) {
    if (slice.length === 1) {
      dom.timelineRangeLabel.textContent = formatClock(new Date(slice[0].ts));
    } else {
      const a = formatClock(new Date(slice[0].ts));
      const b = formatClock(new Date(slice[slice.length - 1].ts));
      dom.timelineRangeLabel.textContent = `${a} – ${b}`;
    }
  }
  if (dom.timelineLiveBtn) {
    dom.timelineLiveBtn.setAttribute('aria-pressed', String(state.timelineLive));
  }
}

function setTimelineTimeframe(tf) {
  state.timelineTimeframe = tf;
  document.querySelectorAll('[data-tf]').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.tf === tf));
  });
  if (tf === 'all') {
    state.timelineLive = true;
    if (dom.timelineScrubber) dom.timelineScrubber.value = '1000';
  }
  renderTimelineWindow();
}

function panTimeline(direction) {
  if (state.history.length < 2) return;
  const winSec = state.timelineTimeframe === 'all' ? 60 : Number(state.timelineTimeframe) || 60;
  const step = Math.max(5, Math.round(winSec * 0.25));
  const curEnd = state.timelineLive ? state.history.length - 1 : state.timelineEndIdx;
  const nextEnd = clamp(curEnd + direction * step, 0, state.history.length - 1);
  state.timelineEndIdx = nextEnd;
  state.timelineLive = nextEnd >= state.history.length - 1;
  if (dom.timelineScrubber) {
    dom.timelineScrubber.value = String(Math.round((nextEnd / Math.max(1, state.history.length - 1)) * 1000));
  }
  renderTimelineWindow();
}

// --- Isotropic image plane (normalized x * aspect, y unchanged) ---
function frameAspect() {
  const videoReady =
    state.source === 'camera' && dom.video.videoWidth > 0 && dom.video.videoHeight > 0;
  if (state.source === 'camera' && !videoReady) return TUNED_ASPECT;

  const aspect = videoReady ? dom.video.videoWidth / dom.video.videoHeight : TUNED_ASPECT;
  if (state.tunedAspect == null) {
    state.tunedAspect = aspect;
    return aspect;
  }
  if (Math.abs(aspect - state.tunedAspect) / state.tunedAspect > 0.25) {
    clearPostureReference();
    state.tunedAspect = aspect;
    if (state.source !== 'idle') {
      showToast('Camera aspect changed — posture baseline will re-seed');
    }
  }
  return aspect;
}

function clearPostureReference() {
  state.baseline.front = null;
  state.baseline.side = null;
  state.decisionModel.front = null;
  state.decisionModel.side = null;
  state.initAssessSamples = { front: [], side: [] };
  state.rollingHistory = { front: [], side: [] };
  state.shiftSamples = [];
  state.shiftMisses = 0;
  state.lastAnchor = null;
  state.downwardPitchSince = null;
  state.depthBaselineSamples = [];
  state.depthSmoothGap = null;
  state.lastDepthResultAt = 0;
  state.positionAdjusting = false;
  state.lowConfidence = false;
  state.cantJudge = false;
  state.shoulderTrackLevel = 'ok';
  state.shoulderTrackPending = null;
  state.shoulderTrackHold = 0;
  state.headOutlineSmooth = null;
  state.suggestRecalibrate = false;
  state.cueSince = { z: null, ratio: null, depth: null };
  state.pendingRecalibrate = state.autoAdapt ? state.pendingRecalibrate : true;
}

function horizontalAngleDeg(dx, dy, aspect) {
  let rad = Math.atan2(dy, dx * aspect);
  if (rad > Math.PI / 2) rad -= Math.PI;
  if (rad < -Math.PI / 2) rad += Math.PI;
  return (rad * 180) / Math.PI;
}

function verticalAngleDeg(dx, dy, aspect) {
  return (Math.atan2(dx * aspect, Math.max(1e-4, dy)) * 180) / Math.PI;
}

function planeDist(ax, ay, bx, by, aspect) {
  return Math.hypot((bx - ax) * aspect, by - ay);
}

function wrapSignedDeg(deg) {
  let d = deg;
  while (d > 90) d -= 180;
  while (d < -90) d += 180;
  return d;
}

function formatSignedDeg(n, digits = 1) {
  const v = Number.isFinite(n) ? n : 0;
  const text = Math.abs(v).toFixed(digits);
  return v >= 0 ? `+${text}` : `-${text}`;
}

// --- Automatic Camera Orientation Classifier (Front vs Side) ---
function classifyCameraView(lm, worldLm) {
  const nose = lm[0];
  const lEar = lm[7];
  const rEar = lm[8];
  const lSh = lm[11];
  const rSh = lm[12];
  if (!nose || !lSh || !rSh) return { view: state.activeView, sideProb: 0, facing: 'Front' };

  const aspect = frameAspect();
  const shSpanX = Math.abs(rSh.x - lSh.x) * aspect;
  const shMidY = (lSh.y + rSh.y) / 2;
  const neckHeight = Math.max(0.08, Math.abs(shMidY - nose.y));
  const widthToNeck = shSpanX / neckHeight;

  const cueWidth = clamp((VIEW_WIDTH_CENTER - widthToNeck) / VIEW_WIDTH_SPAN, 0, 1);

  const lEarVis = lEar?.visibility ?? 0.5;
  const rEarVis = rEar?.visibility ?? 0.5;
  const earVisAsym = Math.abs(lEarVis - rEarVis);
  const earSpanX = lEar && rEar ? Math.abs(rEar.x - lEar.x) * aspect : 0.05 * aspect;
  const earMidX = lEar && rEar ? (lEar.x + rEar.x) / 2 : nose.x;
  const noseOffsetRatio = (Math.abs(nose.x - earMidX) * aspect) / Math.max(0.03 * aspect, earSpanX);
  const cueHead = clamp(Math.max(earVisAsym * 1.3, (noseOffsetRatio - 0.35) / 0.55), 0, 1);

  let cueYaw = cueWidth;
  if (worldLm && worldLm[11] && worldLm[12]) {
    const wDx = Math.abs(worldLm[12].x - worldLm[11].x);
    const wDz = Math.abs(worldLm[12].z - worldLm[11].z);
    const yawDeg = (Math.atan2(wDz, Math.max(0.01, wDx)) * 180) / Math.PI;
    cueYaw = clamp((yawDeg - 34) / 28, 0, 1);
  }

  const sideProb = cueWidth * 0.45 + cueYaw * 0.35 + cueHead * 0.2;

  const dominantEar = rEarVis >= lEarVis ? rEar : lEar;
  const facingRight = dominantEar ? nose.x >= dominantEar.x : true;
  const facing = sideProb >= 0.5 ? (facingRight ? 'Side (Right)' : 'Side (Left)') : 'Front';

  return {
    view: sideProb >= 0.55 ? 'side' : 'front',
    sideProb,
    facing,
  };
}

function updateActiveViewFromClassifier(lm, worldLm) {
  if (state.modePreference !== 'auto') {
    if (state.activeView !== state.modePreference) {
      applyResolvedView(state.modePreference, state.modePreference === 'front' ? 'Front' : 'Side', false);
    }
    return;
  }

  const cls = classifyCameraView(lm, worldLm);
  state.viewConfidence = state.viewConfidence * 0.8 + cls.sideProb * 0.2;

  const targetView =
    state.activeView === 'front'
      ? state.viewConfidence > 0.62
        ? 'side'
        : 'front'
      : state.viewConfidence < 0.38
      ? 'front'
      : 'side';

  if (targetView !== state.activeView) {
    if (state.pendingView === targetView) {
      state.pendingFrames += 1;
    } else {
      state.pendingView = targetView;
      state.pendingFrames = 1;
    }
    if (state.pendingFrames >= 28) {
      applyResolvedView(targetView, cls.facing, true);
      state.pendingView = null;
      state.pendingFrames = 0;
    }
  } else {
    state.pendingView = null;
    state.pendingFrames = 0;
    if (state.facingLabel !== cls.facing) {
      state.facingLabel = cls.facing;
      updateViewBadges();
    }
  }
}

function applyResolvedView(view, facingLabel, announce) {
  state.activeView = view;
  state.facingLabel = facingLabel;
  state.liveScore = null;
  state.lastAnchor = null;
  state.downwardPitchSince = null;
  state.smoothedLm = null;
  state.smoothedWorldLm = null;

  // Keep camera orientation consistent across Front and Side (never mirror-flip on view switch)
  updateViewBadges();

  if (announce && state.source !== 'idle') {
    showToast(`Camera position adapted: ${facingLabel}`);
  }
}

function updateViewBadges() {
  const isAuto = state.modePreference === 'auto';
  const viewText = state.activeView === 'front' ? 'Front' : state.facingLabel;

  dom.detectedViewBadge.textContent =
    state.source === 'idle'
      ? isAuto
        ? 'Auto: Ready'
        : `Locked: ${state.activeView === 'front' ? 'Front' : 'Side'}`
      : isAuto
      ? `Auto: ${viewText}`
      : `Manual: ${viewText}`;

  dom.stageModeTitle.textContent = isAuto
    ? 'Auto-Adaptive Monitor'
    : state.activeView === 'front'
    ? 'Front View Monitor'
    : 'Side Profile Monitor';

  const hasModel = Boolean(state.decisionModel[state.activeView]);
  const depthTag = state.depthEnabled && state.depthReady && state.activeView === 'front' ? ' + Local Depth' : '';
  dom.viewMethodTag.textContent = hasModel
    ? `Personalized classifier${depthTag}`
    : state.activeView === 'front'
    ? `Front 3D + scale${depthTag}`
    : 'Side signed CVA';

  dom.hudCalibChip.textContent =
    state.source === 'idle'
      ? 'Auto-assess: Standby'
      : state.cantJudge
      ? "Can't judge"
      : state.positionAdjusting
      ? 'Adjusting to new position'
      : state.suggestRecalibrate
      ? 'Tap Recalibrate if you moved'
      : hasModel
      ? `Auto-learned (${state.activeView})`
      : state.baseline[state.activeView]
      ? `Auto-assessed (${state.activeView})`
      : 'Auto-assessing...';

  if (dom.recalibrateBtn) {
    dom.recalibrateBtn.classList.toggle('needs-attention', Boolean(state.suggestRecalibrate));
  }
}

// --- Feature Extraction ---
function extractFrontFeatures(lm, worldLm, nowMs = performance.now()) {
  if (!lm) return null;
  const nose = lm[0];
  const lEye = lm[2];
  const rEye = lm[5];
  const lEar = lm[7];
  const rEar = lm[8];
  const lMouth = lm[9];
  const rMouth = lm[10];
  const lSh = lm[11];
  const rSh = lm[12];
  const lElb = lm[13];
  const rElb = lm[14];
  if (!nose || !lSh || !rSh) return null;

  const aspect = frameAspect();
  const shMidX = (lSh.x + rSh.x) / 2;
  const shMidY = (lSh.y + rSh.y) / 2;
  const shoulderWidth = Math.max(0.08 * aspect, planeDist(lSh.x, lSh.y, rSh.x, rSh.y, aspect));

  const noseElev = (shMidY - nose.y) / shoulderWidth;
  const earSpan = lEar && rEar ? planeDist(lEar.x, lEar.y, rEar.x, rEar.y, aspect) : shoulderWidth * 0.41;
  const headToShoulderRatio = earSpan / shoulderWidth;

  // 1) Eye-to-eye distance ratio (steadier than ears when hair covers ears or head turns)
  const eyesVisible = lEye && rEye && (lEye.visibility ?? 0.6) > EYE_VIS_MIN && (rEye.visibility ?? 0.6) > EYE_VIS_MIN;
  const eyeSpan = eyesVisible ? planeDist(lEye.x, lEye.y, rEye.x, rEye.y, aspect) : earSpan * 0.48;
  const eyeToShoulderRatio = eyeSpan / shoulderWidth;

  const earMidX = lEar && rEar ? (lEar.x + rEar.x) / 2 : nose.x;
  const earSpanX = lEar && rEar ? Math.abs(rEar.x - lEar.x) * aspect : 0.05 * aspect;
  const noseOffsetRatio = (Math.abs(nose.x - earMidX) * aspect) / Math.max(0.03 * aspect, earSpanX);

  // 2) Head pitch ratio (distinguishes glancing down at keyboard vs jutting head forward)
  const eyeMidY = eyesVisible ? (lEye.y + rEye.y) / 2 : nose.y - 0.025;
  const earMidY = lEar && rEar ? (lEar.y + rEar.y) / 2 : eyeMidY;
  const mouthMidY = lMouth && rMouth ? (lMouth.y + rMouth.y) / 2 : nose.y + 0.035;
  const faceHeight = Math.max(0.025, mouthMidY - eyeMidY);
  const headPitchRatio = (eyeMidY - earMidY) / faceHeight; // positive = eyes dropped below ears (glancing down)

  // 3) Neck space / shoulder shrug ratio (catches shoulders creeping up toward ears from stress)
  const neckSpaceRatio = (shMidY - earMidY) / shoulderWidth;

  // 4) Chest openness / upper-arm rounding (shoulder -> armpit -> elbow)
  const elbowsVisible =
    lElb && rElb && (lElb.visibility ?? 0) > 0.35 && (rElb.visibility ?? 0) > 0.35;
  const elbowSpanRatio = elbowsVisible
    ? planeDist(lElb.x, lElb.y, rElb.x, rElb.y, aspect) / shoulderWidth
    : null;
  // In 3D world coords, shoulders rolling forward relative to elbows makes (elbowZ - shoulderZ) larger
  let shoulderRollCm = null;
  if (elbowsVisible && worldLm && worldLm[11] && worldLm[12] && worldLm[13] && worldLm[14]) {
    const shZ = (worldLm[11].z + worldLm[12].z) / 2;
    const elbZ = (worldLm[13].z + worldLm[14].z) / 2;
    shoulderRollCm = (elbZ - shZ) * 100;
  }

  let forwardDepthCm = null;
  if (worldLm && worldLm[0] && worldLm[11] && worldLm[12]) {
    const shMidZ = (worldLm[11].z + worldLm[12].z) / 2;
    forwardDepthCm = (shMidZ - worldLm[0].z) * 100;
  }

  // Signed shoulder-line angle. Positive: right shoulder lower in the image after folding to ±90°.
  // Compared with the signed baseline so a static camera roll cancels out.
  const shoulderTiltDeg = horizontalAngleDeg(rSh.x - lSh.x, rSh.y - lSh.y, aspect);
  let headTiltDeg = 0;
  if (eyesVisible) {
    const eyeTiltDeg = horizontalAngleDeg(rEye.x - lEye.x, rEye.y - lEye.y, aspect);
    headTiltDeg = wrapSignedDeg(eyeTiltDeg - shoulderTiltDeg);
  } else if (lEar && rEar) {
    const earTiltDeg = horizontalAngleDeg(rEar.x - lEar.x, rEar.y - lEar.y, aspect);
    headTiltDeg = wrapSignedDeg(earTiltDeg - shoulderTiltDeg);
  }

  return {
    shMidX,
    shMidY,
    noseElev,
    shoulderWidth,
    headToShoulderRatio,
    eyeToShoulderRatio,
    eyeSpan,
    eyesVisible,
    noseOffsetRatio,
    headPitchRatio,
    neckSpaceRatio,
    elbowSpanRatio,
    shoulderRollCm,
    forwardDepthCm,
    localDepthGap: currentDepthGap(nowMs),
    shoulderTiltDeg,
    headTiltDeg,
    noseX: nose.x,
    noseY: nose.y,
  };
}

function detectHeadTurn(feat, base) {
  if (!feat) return false;
  if ((feat.noseOffsetRatio ?? 0) > YAW_NOSE_OFFSET) return true;
  if (!feat.eyesVisible) return false;
  const baseEyeSpan = base?.eyeSpan;
  const baseShoulderWidth = base?.shoulderWidth;
  const shouldersScaledWithHead =
    baseShoulderWidth &&
    feat.shoulderWidth &&
    Math.abs(feat.shoulderWidth - baseShoulderWidth) / Math.max(0.08, baseShoulderWidth) > 0.1;
  // Eye span also shrinks when the chair moves farther away. Only treat that as
  // a turn when the shoulders did not scale with the head.
  if (
    baseEyeSpan &&
    feat.eyeSpan < baseEyeSpan * (1 - YAW_EYE_SPAN_SHRINK) &&
    !shouldersScaledWithHead
  ) {
    return true;
  }
  const baseEyeRatio = base?.eyeToShoulderRatio;
  if (baseEyeRatio && feat.eyeToShoulderRatio < baseEyeRatio * (1 - YAW_EYE_SPAN_SHRINK)) return true;
  return false;
}

function extractSideFeatures(lm) {
  if (!lm) return null;
  const leftVis = (lm[7]?.visibility ?? 0.5) + (lm[11]?.visibility ?? 0.5);
  const rightVis = (lm[8]?.visibility ?? 0.5) + (lm[12]?.visibility ?? 0.5);
  const useLeft = leftVis > rightVis;

  const nose = lm[0];
  const ear = useLeft ? lm[7] : lm[8];
  const sh = useLeft ? lm[11] : lm[12];
  const hip = useLeft ? lm[23] : lm[24];
  if (!ear || !sh) return null;

  const aspect = frameAspect();
  const facingDir = nose && Math.abs(nose.x - ear.x) > 0.008 ? (nose.x >= ear.x ? 1 : -1) : 1;
  const signedForwardDx = (ear.x - sh.x) * facingDir;
  const dy = Math.max(0.02, sh.y - ear.y);
  const signedForwardHeadDeg = verticalAngleDeg(signedForwardDx, dy, aspect);

  let signedTorsoDeg = 0;
  const hipVisible = hip && (hip.visibility ?? 0.6) > 0.45 && hip.y > sh.y + 0.08;
  if (hipVisible) {
    const tDx = (sh.x - hip.x) * facingDir;
    const tDy = Math.max(0.05, hip.y - sh.y);
    signedTorsoDeg = verticalAngleDeg(tDx, tDy, aspect);
  }

  return {
    side: useLeft ? 'left' : 'right',
    shMidX: sh.x,
    shMidY: sh.y,
    shoulderWidth: dy,
    facingDir,
    signedForwardHeadDeg,
    signedTorsoDeg,
    shoulderY: sh.y,
    hipVisible,
  };
}

// --- Lightweight Personalized Decision Classifier ---
function toFrontVec(f) {
  return [
    (f.forwardDepthCm ?? 14.0) / 10, // normalized decimeters
    f.headToShoulderRatio * 10, // ~4.1
    (f.eyeToShoulderRatio ?? 0.2) * 18, // ~3.6 (high-stability front forward-head cue)
    -f.noseElev * 5, // negative so dropping head increases vector along forward-slouch axis
    -(f.neckSpaceRatio ?? 0.76) * 4, // shoulder shrug / neck compression
    (f.localDepthGap ?? 0) * 12,
  ];
}

function toSideVec(s) {
  return [s.signedForwardHeadDeg / SIDE_VEC_DEG_NORM, s.signedTorsoDeg / SIDE_VEC_DEG_NORM, s.shoulderY * 5];
}

function scorePersonalizedModel(view, feat) {
  const model = state.decisionModel[view];
  if (!model) return null;
  const x = view === 'front' ? toFrontVec(feat) : toSideVec(feat);
  // Project (x - upright) onto (forward - upright)
  let dot = 0;
  for (let i = 0; i < x.length; i++) {
    dot += (x[i] - model.uprightVec[i]) * (model.forwardVec[i] - model.uprightVec[i]);
  }
  // projection = 0 at upright, 1.0 at calibrated forward-head pose, < 0 when leaning back
  return dot / Math.max(0.05, model.normSq);
}

// --- Zero-Click Automatic Startup & Periodic Posture Assessment ---
function medianSamples(samples, view) {
  const mid = (key) => {
    const valid = samples.map((s) => s[key]).filter((v) => v !== null && v !== undefined);
    return valid.length ? median(valid) : null;
  };
  if (view === 'front') {
    const zVals = samples.map((s) => s.forwardDepthCm).filter((v) => v !== null && v !== undefined);
    const ratioVals = samples.map((s) => s.eyeToShoulderRatio).filter((v) => v !== null && v !== undefined);
    const depthVals = samples.map((s) => s.localDepthGap).filter((v) => v !== null && v !== undefined);
    return {
      noseElev: mid('noseElev'),
      shoulderWidth: mid('shoulderWidth'),
      headToShoulderRatio: mid('headToShoulderRatio'),
      eyeToShoulderRatio: mid('eyeToShoulderRatio'),
      eyeSpan: mid('eyeSpan'),
      noseOffsetRatio: mid('noseOffsetRatio'),
      headPitchRatio: mid('headPitchRatio'),
      neckSpaceRatio: mid('neckSpaceRatio'),
      elbowSpanRatio: mid('elbowSpanRatio'),
      shoulderRollCm: mid('shoulderRollCm'),
      forwardDepthCm: mid('forwardDepthCm'),
      localDepthGap: mid('localDepthGap'),
      shoulderTiltDeg: mid('shoulderTiltDeg'),
      headTiltDeg: mid('headTiltDeg'),
      noseX: mid('noseX'),
      noseY: mid('noseY'),
      shMidX: mid('shMidX'),
      shMidY: mid('shMidY'),
      zNoiseCm: madSigma(zVals) ?? 1.1,
      ratioNoise: madSigma(ratioVals) ?? 0.012,
      depthNoise: madSigma(depthVals) ?? 0.02,
    };
  }
  return {
    signedForwardHeadDeg: mid('signedForwardHeadDeg'),
    signedTorsoDeg: mid('signedTorsoDeg'),
    shoulderY: mid('shoulderY'),
  };
}

function relativePoseStable(feat, base) {
  if (!feat || !base) return false;
  const ratioBase = Math.max(0.08, base.eyeToShoulderRatio ?? 0.195);
  const ratioDelta = Math.abs((feat.eyeToShoulderRatio ?? ratioBase) - ratioBase) / ratioBase;
  const elevDelta = Math.abs((feat.noseElev ?? 0) - (base.noseElev ?? 0));
  const zDelta =
    feat.forwardDepthCm != null && base.forwardDepthCm != null
      ? Math.abs(feat.forwardDepthCm - base.forwardDepthCm)
      : 0;
  return ratioDelta < 0.07 && elevDelta < 0.09 && zDelta < 3.2;
}

function poseLooksForward(feat, base) {
  if (!feat || !base) return false;
  const ratioBase = Math.max(0.08, base.eyeToShoulderRatio ?? 0.195);
  const ratioExcess = ((feat.eyeToShoulderRatio ?? ratioBase) - ratioBase) / ratioBase;
  const zExcess =
    feat.forwardDepthCm != null && base.forwardDepthCm != null
      ? feat.forwardDepthCm - base.forwardDepthCm
      : 0;
  return ratioExcess > 0.055 || zExcess > 2.4;
}

function anchorFromFeat(feat) {
  return {
    shMidX: feat.shMidX,
    shMidY: feat.shMidY,
    shoulderWidth: feat.shoulderWidth,
    noseX: feat.noseX ?? feat.shMidX,
    noseY: feat.noseY ?? feat.shMidY,
    eyeSpan: feat.eyeSpan ?? feat.shoulderWidth * 0.2,
  };
}

function classifyPositionChange(feat, anchor, base) {
  const posMove = Math.hypot(feat.shMidX - anchor.shMidX, feat.shMidY - anchor.shMidY);
  const scaleMove =
    Math.abs(feat.shoulderWidth - anchor.shoulderWidth) / Math.max(0.08, anchor.shoulderWidth);
  const headMove = Math.hypot((feat.noseX ?? feat.shMidX) - anchor.noseX, (feat.noseY ?? feat.shMidY) - anchor.noseY);
  const headScaleMove =
    Math.abs((feat.eyeSpan ?? anchor.eyeSpan) - anchor.eyeSpan) / Math.max(0.02, anchor.eyeSpan);
  const shDy = feat.shMidY - anchor.shMidY;
  const noseDy = (feat.noseY ?? feat.shMidY) - anchor.noseY;
  const translatedTogether = posMove > 0.09 && headMove > 0.07 && Math.abs(shDy - noseDy) < 0.045;
  const scaledTogether = scaleMove > 0.12 && Math.abs(scaleMove - headScaleMove) < 0.12;
  const lidTilt = Math.abs(shDy) > 0.055 && Math.abs(shDy - noseDy) < 0.035 && headMove > 0.045;
  const moved = translatedTogether || scaledTogether || lidTilt || posMove > 0.11 || scaleMove > 0.16;
  if (!moved) return 'none';
  // Head and shoulders moving together is a chair/camera change even if one
  // noisy frame makes the stacked pose look slightly different.
  if (translatedTogether || scaledTogether || lidTilt) return 'reposition';
  if (poseLooksForward(feat, base)) return 'posture';
  return 'ambiguous';
}

function uprightRank(view, feat) {
  // Higher rank = taller, more stacked, less forward head, shoulders relaxed down
  if (!feat) return -Infinity;
  if (view === 'front') {
    const depthTerm = feat.forwardDepthCm !== null && feat.forwardDepthCm !== undefined ? -feat.forwardDepthCm * 0.12 : 0;
    const localDepthTerm = feat.localDepthGap !== null && feat.localDepthGap !== undefined ? -feat.localDepthGap * 3.0 : 0;
    const eyeTerm = feat.eyeToShoulderRatio !== undefined && feat.eyeToShoulderRatio !== null ? -feat.eyeToShoulderRatio * 6.5 : 0;
    const neckTerm = feat.neckSpaceRatio !== undefined && feat.neckSpaceRatio !== null ? feat.neckSpaceRatio * UPRIGHT_NECK_WEIGHT : 0;
    const nose = feat.noseElev ?? 0;
    const headRatio = feat.headToShoulderRatio ?? 0;
    const rollTerm = -Math.abs(feat.headTiltDeg ?? 0) * 0.45;
    const pitchTerm = -Math.max(0, (feat.headPitchRatio ?? -0.15) + 0.08) * 7.5;
    return (
      nose * UPRIGHT_NOSE_WEIGHT +
      neckTerm -
      headRatio * 3.0 +
      eyeTerm +
      depthTerm +
      localDepthTerm +
      rollTerm +
      pitchTerm
    );
  }
  return -(feat.signedForwardHeadDeg ?? 0) - (feat.signedTorsoDeg ?? 0) * 0.4;
}

function blendBaseline(view, prev, target, alpha) {
  if (!prev) return target;
  const out = {};
  for (const k of Object.keys(target)) {
    const pv = prev[k];
    const tv = target[k];
    if (tv === null || tv === undefined) out[k] = pv;
    else if (pv === null || pv === undefined) out[k] = tv;
    else out[k] = pv * (1 - alpha) + tv * alpha;
  }
  return out;
}

function runPeriodicAssessment(view) {
  const hist = state.rollingHistory[view];
  if (!hist || hist.length < 12) return;
  const base = state.baseline[view];
  if (!base) return;

  // Keep samples that still look like the current sitting pose. Gradual slouch
  // is excluded so it cannot become the new "upright" baseline.
  const stable =
    view === 'front'
      ? hist.filter((s) => relativePoseStable(s, base) && !poseLooksForward(s, base))
      : hist.filter((s) => Math.abs((s.signedForwardHeadDeg ?? 0) - (base.signedForwardHeadDeg ?? 0)) < 4);
  if (stable.length >= 8) {
    const typical = medianSamples(stable, view);
    state.baseline[view] = blendBaseline(view, base, typical, 0.16);
    if (view === 'front') {
      state.baseline[view].zNoiseCm = typical.zNoiseCm ?? base.zNoiseCm;
      state.baseline[view].ratioNoise = typical.ratioNoise ?? base.ratioNoise;
      if (typical.localDepthGap != null) {
        state.baseline[view].localDepthGap = typical.localDepthGap;
        state.baseline[view].depthNoise = typical.depthNoise ?? base.depthNoise;
      } else {
        state.baseline[view].localDepthGap = base.localDepthGap;
      }
    }
  }
  state.assessmentCount += 1;

  // Train the personalized model only when the weaker frames actually show
  // forward-head drift relative to the shoulders, not ordinary noise.
  if (view === 'front') {
    const forwardish = hist.filter((s) => poseLooksForward(s, state.baseline[view]));
    if (forwardish.length >= 6 && stable.length >= 6) {
      const uprightEst = medianSamples(stable, view);
      const forwardEst = medianSamples(forwardish, view);
      const uVec = toFrontVec(uprightEst);
      const fVec = toFrontVec(forwardEst);
      let normSq = 0;
      for (let i = 0; i < uVec.length; i++) {
        const d = fVec[i] - uVec[i];
        normSq += d * d;
      }
      const ratioGrew =
        (forwardEst.eyeToShoulderRatio ?? 0) > (uprightEst.eyeToShoulderRatio ?? 0) + 0.012;
      const zGrew =
        forwardEst.forwardDepthCm != null &&
        uprightEst.forwardDepthCm != null &&
        forwardEst.forwardDepthCm > uprightEst.forwardDepthCm + 1.6;
      if (normSq > 0.12 && (ratioGrew || zGrew)) {
        state.decisionModel[view] = { uprightVec: uVec, forwardVec: fVec, normSq };
      }
    }
  }

  updateViewBadges();
}

function runAutoAssessment(feat, nowMs) {
  if (state.source === 'idle') return;
  const collecting = state.autoAdapt || state.pendingRecalibrate;
  if (!collecting && !state.baseline[state.activeView]) return;

  const view = state.activeView;
  const shouldersLevel = view === 'front' ? Math.abs(feat.shoulderTiltDeg) < SHOULDER_LEVEL_DEG : true;
  const headTurned = view === 'front' && detectHeadTurn(feat, state.baseline[view]);
  const sampleOk = shouldersLevel && !headTurned;

  // 1) Zero-click initial assessment (first ~1.5s). Seed from the median pose.
  if (!state.baseline[view]) {
    if (!collecting) return;
    if (sampleOk) {
      state.initAssessSamples[view].push(feat);
      if (state.initAssessSamples[view].length >= 24) {
        state.baseline[view] = medianSamples(state.initAssessSamples[view], view);
        state.initAssessSamples[view] = [];
        state.pendingRecalibrate = false;
        state.lastPeriodicAssessAt = nowMs;
        state.lastAnchor = anchorFromFeat(feat);
        state.depthBaselineSamples = [];
        state.positionAdjusting = false;
        updateViewBadges();
        showToast(`Posture automatically assessed (${view} view)`);
      }
    }
    return;
  }

  // Fill a missing depth baseline as soon as Depth Anything is producing
  // stable readings. Until then depth does not score.
  if (
    view === 'front' &&
    state.baseline.front &&
    state.baseline.front.localDepthGap == null &&
    feat.localDepthGap != null &&
    relativePoseStable(feat, state.baseline.front)
  ) {
    state.depthBaselineSamples.push(feat.localDepthGap);
    if (state.depthBaselineSamples.length >= 8) {
      state.baseline.front.localDepthGap = median(state.depthBaselineSamples);
      state.baseline.front.depthNoise = madSigma(state.depthBaselineSamples) ?? 0.02;
      state.depthBaselineSamples = [];
    }
  }

  if (state.autoAdapt && nowMs - state.lastHistoryPushAt >= 1000 && sampleOk && !state.positionAdjusting) {
    state.lastHistoryPushAt = nowMs;
    const hist = state.rollingHistory[view];
    hist.push(feat);
    if (hist.length > 45) hist.shift();

    if (nowMs - state.lastPeriodicAssessAt >= 30000 && hist.length >= 12) {
      state.lastPeriodicAssessAt = nowMs;
      runPeriodicAssessment(view);
    }
  }

  // 3) Reposition detection (chair scoot, desk move, or laptop lid tilt)
  if (!state.lastAnchor) {
    state.lastAnchor = anchorFromFeat(feat);
    return;
  }

  const change = classifyPositionChange(feat, state.lastAnchor, state.baseline[view]);
  if (change === 'reposition' && sampleOk) {
    state.shiftMisses = 0;
    state.shiftSamples.push(feat);
    if (state.shiftSamples.length >= 5) state.positionAdjusting = true;
    if (state.shiftSamples.length >= 22) {
      if (state.autoAdapt) {
        state.baseline[view] = medianSamples(state.shiftSamples, view);
        state.rollingHistory[view] = [];
        state.decisionModel[view] = null;
        state.depthBaselineSamples = [];
        state.lastAnchor = anchorFromFeat(feat);
        state.suggestRecalibrate = false;
        showToast('New position settled — baseline reset');
      } else {
        state.suggestRecalibrate = true;
        showToast('Position changed — tap Recalibrate to set a new baseline');
      }
      state.shiftSamples = [];
      state.positionAdjusting = false;
      state.lastPeriodicAssessAt = nowMs;
      updateViewBadges();
    }
    return;
  }

  if (change === 'ambiguous' && sampleOk) {
    state.shiftMisses = 0;
    state.shiftSamples.push(feat);
    if (state.shiftSamples.length >= 8) {
      state.suggestRecalibrate = true;
      state.positionAdjusting = false;
    }
    if (state.shiftSamples.length >= 22) {
      // Keep the posture baseline, but accept the new seat so this does not
      // retrigger forever. Recalibrate stays highlighted.
      state.lastAnchor = anchorFromFeat(feat);
      state.shiftSamples = [];
      showToast('Position change unclear — tap Recalibrate if you moved the chair or lid');
      updateViewBadges();
    }
    return;
  }

  if (change === 'posture') {
    state.shiftSamples = [];
    state.shiftMisses = 0;
    state.positionAdjusting = false;
    return;
  }

  // Tolerate isolated missed frames instead of wiping a real settle.
  if (state.shiftSamples.length) {
    state.shiftMisses += 1;
    if (state.shiftMisses <= 4) return;
  }
  state.shiftSamples = [];
  state.shiftMisses = 0;
  state.positionAdjusting = false;
}

// --- Harsher, Directional Posture Evaluation ---
function evaluatePosture(lm, worldLm, nowMs) {
  // View changes clear the smoothed landmarks for one frame.
  if (!lm) return null;
  const sensMult = state.alerts.sensitivity === 1 ? 0.82 : state.alerts.sensitivity === 3 ? 1.3 : 1.05;

  if (state.activeView === 'front') {
    const f = extractFrontFeatures(lm, worldLm, nowMs);
    if (!f) return null;

    const quality = shoulderTrackingQuality(lm);
    state.lowConfidence = quality.low;
    state.cantJudge = quality.cantJudge;

    const isHeadTurned = detectHeadTurn(f, state.baseline.front);
    f.isHeadTurned = isHeadTurned;
    runAutoAssessment(f, nowMs);

    if (!state.baseline.front) {
      return {
        score: 88,
        issue: 'Assessing',
        cue: 'Hold still for a moment while Aligned learns your upright pose.',
        isForwardHead: false,
        adjusting: false,
        assessing: true,
        lowConfidence: quality.low,
        suggestRecalibrate: false,
        signals: [
          { name: 'Forward Head', pct: 88, label: 'Assessing' },
          { name: 'Head Elevation', pct: 88, label: 'Assessing' },
          { name: 'Shoulders & Chest', pct: 88, label: 'Assessing' },
        ],
      };
    }

    if (quality.cantJudge) {
      return {
        score: null,
        issue: "Can't judge",
        cue: "Can't judge posture until the shoulders are back in frame.",
        isForwardHead: false,
        adjusting: false,
        lowConfidence: true,
        cantJudge: true,
        suggestRecalibrate: state.suggestRecalibrate,
        signals: [
          { name: 'Forward Head', pct: 0, label: "Can't judge" },
          { name: 'Head Elevation', pct: 0, label: "Can't judge" },
          { name: 'Shoulders & Chest', pct: 0, label: "Can't judge" },
        ],
      };
    }

    if (state.positionAdjusting) {
      return {
        score: 90,
        issue: 'Adjusting',
        cue: 'Position changed — settling, then a new baseline will be taken.',
        isForwardHead: false,
        adjusting: true,
        lowConfidence: quality.low,
        cantJudge: false,
        suggestRecalibrate: state.suggestRecalibrate,
        signals: [
          { name: 'Forward Head', pct: 90, label: 'Adjusting' },
          { name: 'Head Elevation', pct: 90, label: 'Adjusting' },
          { name: 'Shoulders & Chest', pct: 90, label: 'Adjusting' },
        ],
      };
    }

    const base = state.baseline.front;

    // 1. HARSH DIRECTIONAL Forward Head (leaning back = 0 penalty; forward = steep nonlinear penalty)
    const forwardRatioExcess = Math.max(
      0,
      (f.headToShoulderRatio - base.headToShoulderRatio) / Math.max(0.2, base.headToShoulderRatio)
    );
    const eyeForwardExcess = Math.max(
      0,
      (f.eyeToShoulderRatio - (base.eyeToShoulderRatio ?? 0.195)) / Math.max(0.1, base.eyeToShoulderRatio ?? 0.195)
    );
    // Pitch filter: distinguish glancing down at keyboard vs. true forward-head poke
    const pitchDelta = f.headPitchRatio - (base.headPitchRatio ?? -0.15);
    const downwardPitch = pitchDelta > PITCH_PENALTY_START;
    if (isHeadTurned || !downwardPitch) {
      state.downwardPitchSince = null;
    } else if (state.downwardPitchSince == null) {
      state.downwardPitchSince = nowMs;
    }
    const pitchSustained =
      state.downwardPitchSince != null && nowMs - state.downwardPitchSince >= PITCH_GLANCE_MS;
    const isGlancingDown = !pitchSustained && pitchDelta > 0.35 && eyeForwardExcess < 0.045;

    let forwardPenalty = 0;
    let forwardLabel = 'Stacked';
    let isReclined = false;

    const combined2D = eyeForwardExcess * 0.65 + forwardRatioExcess * 0.35;
    const zNoise = Math.max(0.7, base.zNoiseCm ?? 1.1);
    const ratioNoise = Math.max(0.008, base.ratioNoise ?? 0.012);
    const depthNoise = Math.max(0.012, base.depthNoise ?? 0.02);
    const zStart = Math.max(1.8, 2.6 * zNoise);
    const ratioStart = Math.max(0.038, 2.6 * ratioNoise);
    const depthStart = Math.max(0.05, 2.6 * depthNoise);

    const zExcess =
      f.forwardDepthCm !== null && base.forwardDepthCm !== null ? f.forwardDepthCm - base.forwardDepthCm : 0;
    const depthReadyToScore = f.localDepthGap !== null && base.localDepthGap !== null;
    const gapExcess = depthReadyToScore ? f.localDepthGap - base.localDepthGap : 0;

    const zFwd = quality.level === 'ok' && zExcess > zStart;
    const ratioFwd = combined2D > ratioStart;
    const depthFwd = depthReadyToScore && gapExcess > depthStart;

    const markCue = (key, active) => {
      if (active) {
        if (state.cueSince[key] == null) state.cueSince[key] = nowMs;
      } else {
        state.cueSince[key] = null;
      }
      return state.cueSince[key] != null && nowMs - state.cueSince[key] >= 1600;
    };
    const zSustained = markCue('z', zFwd);
    const ratioSustained = markCue('ratio', ratioFwd);
    const depthSustained = markCue('depth', depthFwd);

    const agreeCount = (zFwd ? 1 : 0) + (ratioFwd ? 1 : 0) + (depthFwd ? 1 : 0);
    const largeRatio = combined2D > Math.max(0.09, 4.2 * ratioNoise) && ratioSustained;
    const largeZ = zExcess > Math.max(3.6, 4.0 * zNoise) && zSustained && quality.level === 'ok';
    const largeDepth = gapExcess > Math.max(0.11, 4.0 * depthNoise) && depthSustained;
    const canScoreForward =
      agreeCount >= 2 || largeRatio || (largeZ && combined2D > ratioStart * 0.45) || (largeDepth && ratioFwd);

    let zPen = 0;
    let ratioPen = 0;
    let depthPen = 0;
    if (canScoreForward) {
      if (zFwd) {
        const eff = zExcess - zStart * 0.55;
        zPen = clamp((eff * 9.2 + Math.max(0, eff) * Math.max(0, eff) * 0.7) * sensMult, 0, 72);
      }
      if (ratioFwd) {
        ratioPen = clamp((combined2D - ratioStart * 0.6) * 210 * sensMult, 0, 76);
      }
      if (depthFwd) {
        depthPen = clamp(gapExcess * 200 * sensMult, 0, 64);
      }
      forwardPenalty = clamp(Math.max(zPen, ratioPen, depthPen, zPen * 0.45 + ratioPen * 0.7 + depthPen * 0.35), 0, 78);
    }

    if (zExcess < -1.8 && combined2D < 0.02) {
      isReclined = true;
    } else if (f.eyeToShoulderRatio < (base.eyeToShoulderRatio ?? 0.195) * 0.95 && forwardPenalty < 8) {
      isReclined = true;
    }

    const modelProj = scorePersonalizedModel('front', f);
    if (modelProj !== null && modelProj > 0.35 && agreeCount >= 1 && canScoreForward) {
      const modelPen = clamp((modelProj - 0.2) * 55 * sensMult, 0, 48);
      forwardPenalty = Math.max(forwardPenalty, Math.min(forwardPenalty + 8, modelPen));
    }

    if (forwardPenalty >= 8) {
      if (ratioPen >= zPen && ratioPen >= depthPen) {
        forwardLabel = `Scale +${Math.round(combined2D * 100)}% fwd`;
      } else if (depthPen >= zPen && depthPen >= ratioPen) {
        forwardLabel = `Depth +${Math.round(gapExcess * 100)}% fwd`;
      } else {
        forwardLabel = `+${zExcess.toFixed(1)} cm forward`;
      }
    } else if (isReclined) {
      forwardLabel = 'Reclined / Back';
    } else if (!depthReadyToScore && state.depthEnabled && state.depthReady) {
      forwardLabel = 'Depth learning';
    } else if (quality.level === 'partial') {
      forwardLabel = 'Partial tracking';
    }

    const forwardScore = clamp(100 - forwardPenalty * 1.35, 5, 100);

    // 2. Head Drop / Neck Flexion (dampened slightly when simply glancing down at keyboard)
    const elevDrop = Math.max(0, (base.noseElev - f.noseElev) / Math.max(0.2, base.noseElev));
    const pitchFactor = isGlancingDown ? 0.45 : 1.0;
    const headDropPenalty = elevDrop > 0.04 ? clamp((elevDrop - 0.03) * 165 * sensMult * pitchFactor, 0, 46) : 0;

    const rollDelta = wrapSignedDeg((f.headTiltDeg ?? 0) - (base.headTiltDeg ?? 0));
    const headRollExcess = Math.max(0, Math.abs(rollDelta) - HEAD_ROLL_DEADZONE_DEG);
    let headRollPenalty = clamp(headRollExcess * HEAD_ROLL_PER_DEG * sensMult, 0, HEAD_ROLL_CAP);
    let headPitchPenalty =
      pitchSustained && pitchDelta > PITCH_PENALTY_START
        ? clamp((pitchDelta - PITCH_PENALTY_START) * PITCH_PENALTY_PER * sensMult, 0, PITCH_PENALTY_CAP)
        : 0;
    if (isHeadTurned) {
      headRollPenalty *= 0.5;
      headPitchPenalty *= 0.5;
    }

    const headScore = clamp(100 - (headDropPenalty + headRollPenalty + headPitchPenalty) * 1.9, 8, 100);

    // 3. Shoulders, Chest Rounding & Tension (signed tilt vs baseline + shrug + rolled-in upper arms)
    const baseTilt = base.shoulderTiltDeg ?? 0;
    const tiltDelta = Math.max(0, Math.abs(f.shoulderTiltDeg - baseTilt) - SHOULDER_TILT_DEADZONE_DEG);
    const tiltPenalty = clamp(tiltDelta * SHOULDER_TILT_PENALTY_PER_DEG * sensMult, 0, 16);
    const baseNeck = base.neckSpaceRatio ?? PLANE_NECK_SPACE_BASE;
    const shrugDrop = Math.max(0, (baseNeck - f.neckSpaceRatio) / Math.max(0.2, baseNeck));
    const shrugPenalty = shrugDrop > 0.07 ? clamp((shrugDrop - 0.05) * 125 * sensMult, 0, 24) : 0;

    // Rounded shoulders / chest caving in (upper arms pulling inward or shoulders rolling forward in 3D)
    let chestRoundPenalty = 0;
    if (f.elbowSpanRatio !== null && base.elbowSpanRatio !== null) {
      const armPinch = Math.max(0, (base.elbowSpanRatio - f.elbowSpanRatio) / Math.max(0.5, base.elbowSpanRatio));
      if (armPinch > 0.06) {
        chestRoundPenalty += clamp((armPinch - 0.05) * 95 * sensMult, 0, 20);
      }
    }
    if (f.shoulderRollCm !== null && base.shoulderRollCm !== null) {
      const rollExcess = Math.max(0, f.shoulderRollCm - base.shoulderRollCm);
      if (rollExcess > 1.8) {
        chestRoundPenalty = Math.max(chestRoundPenalty, clamp((rollExcess - 1.5) * 3.8 * sensMult, 0, 22));
      }
    }

    const shoulderTotalPenalty = clamp(tiltPenalty + shrugPenalty + chestRoundPenalty, 0, 36);
    const shoulderScore = clamp(100 - shoulderTotalPenalty * 2.5, 10, 100);

    const score = clamp(
      100 - (forwardPenalty + headDropPenalty + shoulderTotalPenalty + headRollPenalty + headPitchPenalty),
      0,
      100
    );

    let issue = 'Aligned';
    let cue = isReclined
      ? 'Relaxed & back — no forward-head strain detected.'
      : isGlancingDown
      ? 'Glancing down — neck still stacked over shoulders.'
      : 'Posture aligned — head stacked over shoulders, chest open.';

    if (quality.level === 'partial' && score >= 70 && forwardPenalty < 18) {
      cue = quality.reason;
    }
    if (state.suggestRecalibrate && issue === 'Aligned') {
      cue = 'Position may have changed. Tap Recalibrate if you moved the chair or laptop lid.';
    }

    const headCueActive = headRollPenalty >= 4 || headPitchPenalty >= 4;
    if ((score < 80 || headCueActive) && issue !== 'Low confidence') {
      if (forwardPenalty >= headDropPenalty && forwardPenalty >= shoulderTotalPenalty && forwardPenalty >= headRollPenalty && forwardPenalty >= headPitchPenalty) {
        issue = 'Head too far forward';
        cue = 'Gently glide your chin and head back over your shoulders.';
      } else if (headPitchPenalty >= headRollPenalty && headPitchPenalty >= headDropPenalty && headPitchPenalty >= shoulderTotalPenalty && headPitchPenalty >= 4) {
        issue = 'Chin down / neck bent';
        cue = 'Lift your chin and stack your head back over your shoulders.';
      } else if (headRollPenalty >= headDropPenalty && headRollPenalty >= shoulderTotalPenalty && headRollPenalty >= 4) {
        issue = 'Head tilted to one side';
        cue = 'Level your head so both eyes sit even with the horizon.';
      } else if (chestRoundPenalty >= shrugPenalty && chestRoundPenalty >= headDropPenalty && chestRoundPenalty >= 8) {
        issue = 'Rounded shoulders / closed chest';
        cue = 'Roll your shoulders back and down to open your chest for fuller breaths.';
      } else if (shrugPenalty >= headDropPenalty && shrugPenalty >= tiltPenalty) {
        issue = 'Shrugged / tense shoulders';
        cue = 'Relax and drop your shoulders away from your ears for deeper breaths.';
      } else if (headDropPenalty >= shoulderTotalPenalty) {
        issue = 'Head drop / neck slouch';
        cue = 'Lift your chin slightly and lengthen the back of your neck.';
      } else if (score < 80) {
        issue = 'Uneven shoulders';
        cue = 'Drop and level both shoulders to relieve upper-back tension.';
      }
    }

    const elevLabel = isGlancingDown
      ? 'Glancing down'
      : pitchSustained && pitchDelta > PITCH_PENALTY_START
      ? 'Chin down'
      : elevDrop < 0.05
      ? 'Upright'
      : `-${Math.round(elevDrop * 100)}% drop`;
    const pitchSign = pitchDelta >= 0 ? '+' : '';

    return {
      score,
      issue,
      cue,
      isForwardHead: forwardPenalty >= 15,
      adjusting: false,
      lowConfidence: quality.low,
      cantJudge: false,
      suggestRecalibrate: state.suggestRecalibrate,
      rollDelta,
      pitchDelta,
      headRollPenalty,
      headPitchPenalty,
      isHeadTurned,
      pitchSustained,
      signals: [
        { name: 'Forward Head', pct: forwardScore, label: forwardLabel },
        {
          name: 'Head Elevation',
          pct: headScore,
          label: `${elevLabel} · roll ${formatSignedDeg(rollDelta)}° · pitch ${pitchSign}${pitchDelta.toFixed(2)}`,
        },
        {
          name: 'Shoulders & Chest',
          pct: shoulderScore,
          label:
            chestRoundPenalty >= 9
              ? `Rounded / caved in · ${formatSignedDeg(f.shoulderTiltDeg)}° (base ${formatSignedDeg(baseTilt)}°)`
              : shrugPenalty >= 10
              ? `Shrugged / tight · ${formatSignedDeg(f.shoulderTiltDeg)}° (base ${formatSignedDeg(baseTilt)}°)`
              : `${formatSignedDeg(f.shoulderTiltDeg)}° (base ${formatSignedDeg(baseTilt)}°)`,
        },
      ],
    };
  } else {
    const s = extractSideFeatures(lm);
    if (!s) return null;

    runAutoAssessment(s, nowMs);

    const base = state.baseline.side || {
      signedForwardHeadDeg: SIDE_FWD_BASE_DEG,
      signedTorsoDeg: SIDE_TORSO_BASE_DEG,
      shoulderY: 0.48,
    };

    // 1. HARSH DIRECTIONAL Forward Head (positive = forward -> steep curve; negative = back -> 0 penalty)
    const fhForwardExcess = s.signedForwardHeadDeg - base.signedForwardHeadDeg;
    let fhPenalty = 0;
    if (fhForwardExcess > FH_EXCESS_START_DEG) {
      const eff = fhForwardExcess - FH_EXCESS_OFFSET_DEG;
      fhPenalty = clamp((eff * FH_LINEAR_PER_DEG + eff * eff * FH_QUAD_PER_DEG2) * sensMult, 0, 76);
    }

    // Model can add a penalty. It cannot clear one the pose already earned.
    const modelProj = scorePersonalizedModel('side', s);
    if (modelProj !== null && modelProj > 0.25) {
      fhPenalty = Math.max(fhPenalty, clamp((modelProj - 0.15) * 78 * sensMult, 0, 80));
    }

    const fhScore = clamp(100 - fhPenalty * 1.32, 5, 100);
    const fhLabel =
      fhForwardExcess <= -FH_BACK_MARGIN_DEG
        ? `${formatSignedDeg(s.signedForwardHeadDeg, 0)}° (base ${formatSignedDeg(base.signedForwardHeadDeg, 0)}°) back`
        : fhForwardExcess <= FH_STACKED_DEG
        ? `Stacked ${formatSignedDeg(s.signedForwardHeadDeg, 0)}° (base ${formatSignedDeg(base.signedForwardHeadDeg, 0)}°)`
        : `${formatSignedDeg(fhForwardExcess, 0)}° vs base (${formatSignedDeg(s.signedForwardHeadDeg, 0)}°)`;

    // 2. Forward Upper-Back Rounding.
    // Hip-visible path is a true degree. The shoulder-Y fallback stays in its original unit.
    let torsoForwardExcess = 0;
    let torsoPenalty = 0;
    if (s.hipVisible) {
      torsoForwardExcess = Math.max(0, s.signedTorsoDeg - base.signedTorsoDeg);
      if (torsoForwardExcess > TORSO_EXCESS_START_DEG) {
        torsoPenalty = clamp(
          (torsoForwardExcess - TORSO_EXCESS_OFFSET_DEG) * TORSO_LINEAR_PER_DEG * sensMult,
          0,
          40
        );
      }
    } else {
      torsoForwardExcess = Math.max(0, (s.shoulderY - base.shoulderY) * 120);
      if (torsoForwardExcess > 3.5) {
        torsoPenalty = clamp((torsoForwardExcess - 2.5) * 2.4 * sensMult, 0, 40);
      }
    }
    const torsoScore = clamp(100 - torsoPenalty * 2.1, 10, 100);
    const torsoLabel = s.hipVisible
      ? s.signedTorsoDeg < TORSO_RECLINE_DEG
        ? `Reclined ${formatSignedDeg(s.signedTorsoDeg, 0)}° (base ${formatSignedDeg(base.signedTorsoDeg, 0)}°)`
        : torsoForwardExcess <= TORSO_STACKED_DEG
        ? `Stacked ${formatSignedDeg(s.signedTorsoDeg, 0)}° (base ${formatSignedDeg(base.signedTorsoDeg, 0)}°)`
        : `${formatSignedDeg(torsoForwardExcess, 0)}° vs base (${formatSignedDeg(s.signedTorsoDeg, 0)}°)`
      : torsoForwardExcess <= 4
      ? 'Stacked'
      : 'Slumped';

    // 3. Chest & neck openness estimated from head and torso stack (not a breathing measurement)
    const opennessScore = clamp(100 - (fhPenalty * 0.95 + torsoPenalty * 1.1), 8, 100);
    const score = clamp(100 - (fhPenalty + torsoPenalty), 4, 100);

    let issue = 'Aligned';
    let cue =
      fhForwardExcess <= -FH_BACK_MARGIN_DEG
        ? 'Head resting back — zero forward-head strain.'
        : 'Side profile aligned — ear stacked over the shoulder.';

    if (score < 80) {
      if (fhPenalty >= torsoPenalty) {
        issue = 'Head too far forward';
        cue = 'Gently draw your chin back so your ear stacks over your shoulder.';
      } else {
        issue = 'Upper-back rounding';
        cue = 'Lift your sternum and unround your upper back.';
      }
    }

    return {
      score,
      issue,
      cue,
      isForwardHead: fhPenalty >= 15,
      facingDir: s.facingDir,
      signals: [
        { name: 'Forward Head', pct: fhScore, label: fhLabel },
        { name: 'Thoracic Stack', pct: torsoScore, label: torsoLabel },
        {
          name: 'Chest & Neck Openness (est.)',
          pct: opennessScore,
          label: opennessScore >= 78 ? 'Open (est.)' : opennessScore >= 52 ? 'Mild (est.)' : 'Closed (est.)',
        },
      ],
    };
  }
}

// --- Synthetic Demo Landmarks ---
function generateDemoFrame(tSec) {
  let simView = state.modePreference === 'side' ? 'side' : 'front';
  let forwardAmt = 0;

  if (state.demoPreset === 'switchview') {
    simView = Math.floor(tSec / 5) % 2 === 0 ? 'front' : 'side';
    forwardAmt = 0.22 + Math.sin(tSec * 1.4) * 0.18;
  } else if (state.demoPreset === 'upright') {
    forwardAmt = 0.03 + Math.sin(tSec * 1.2) * 0.02;
  } else if (state.demoPreset === 'leanback') {
    forwardAmt = -0.45 + Math.sin(tSec * 1.0) * 0.04;
  } else if (state.demoPreset === 'forward') {
    forwardAmt = 0.85 + Math.sin(tSec * 1.3) * 0.04;
  } else {
    const cycle = (tSec % 24) / 24;
    if (cycle < 0.28) forwardAmt = 0.04;
    else if (cycle < 0.45) forwardAmt = 0.04 + ((cycle - 0.28) / 0.17) * 0.82;
    else if (cycle < 0.72) forwardAmt = 0.86;
    else if (cycle < 0.88) forwardAmt = -0.35;
    else forwardAmt = 0.04;
  }

  const breath = Math.sin(tSec * 2.1) * 0.004;
  const lm = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.1 }));
  const worldLm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0.1 }));

  if (simView === 'front') {
    const posFwd = Math.max(0, forwardAmt);
    const backAmt = Math.max(0, -forwardAmt);

    const shW = 0.34 + posFwd * 0.04 - backAmt * 0.02;
    const earHalf = 0.07 * (1 + posFwd * 0.24 - backAmt * 0.08);
    const eyeHalf = earHalf * 0.48;
    const shY = 0.58 - posFwd * 0.015 + breath;
    const tilt = posFwd * 0.016;
    const headDrop = posFwd * 0.065 - backAmt * 0.01;

    lm[0] = { x: 0.5, y: 0.33 + headDrop + breath, z: -0.14 - posFwd * 0.09, visibility: 0.98 };
    lm[2] = { x: 0.5 - eyeHalf, y: 0.31 + headDrop + breath, z: -0.13 - posFwd * 0.09, visibility: 0.98 };
    lm[5] = { x: 0.5 + eyeHalf, y: 0.31 + headDrop + breath, z: -0.13 - posFwd * 0.09, visibility: 0.98 };
    lm[7] = { x: 0.5 - earHalf, y: 0.32 + headDrop, z: -0.04, visibility: 0.96 };
    lm[8] = { x: 0.5 + earHalf, y: 0.32 + headDrop, z: -0.04, visibility: 0.96 };
    lm[9] = { x: 0.5 - eyeHalf * 0.65, y: 0.365 + headDrop + breath, z: -0.12, visibility: 0.95 };
    lm[10] = { x: 0.5 + eyeHalf * 0.65, y: 0.365 + headDrop + breath, z: -0.12, visibility: 0.95 };
    lm[11] = { x: 0.5 - shW / 2, y: shY - tilt, z: 0, visibility: 0.98 };
    lm[12] = { x: 0.5 + shW / 2, y: shY + tilt, z: 0, visibility: 0.98 };
    const elbHalf = (shW / 2) * (1.12 - posFwd * 0.16);
    lm[13] = { x: 0.5 - elbHalf, y: shY + 0.24 - tilt, z: 0.04 + posFwd * 0.05, visibility: 0.9 };
    lm[14] = { x: 0.5 + elbHalf, y: shY + 0.24 + tilt, z: 0.04 + posFwd * 0.05, visibility: 0.9 };
    lm[23] = { x: 0.39, y: 0.88, z: 0, visibility: 0.65 };
    lm[24] = { x: 0.61, y: 0.88, z: 0, visibility: 0.65 };

    worldLm[11] = { x: -0.18, y: 0.0, z: -posFwd * 0.04, visibility: 0.98 };
    worldLm[12] = { x: 0.18, y: 0.0, z: -posFwd * 0.04, visibility: 0.98 };
    worldLm[13] = { x: -0.21, y: 0.26, z: 0.02 + posFwd * 0.03, visibility: 0.9 };
    worldLm[14] = { x: 0.21, y: 0.26, z: 0.02 + posFwd * 0.03, visibility: 0.9 };
    worldLm[0] = { x: 0.0, y: -0.24, z: -(0.14 + posFwd * 0.09 - backAmt * 0.05), visibility: 0.98 };
  } else {
    const posFwd = Math.max(0, forwardAmt);
    const backAmt = Math.max(0, -forwardAmt);

    const hipX = 0.44;
    const hipY = 0.84;
    const shX = hipX + 0.018 + posFwd * 0.06 - backAmt * 0.045;
    const shY = 0.51 + posFwd * 0.03 + breath;
    const earX = shX + 0.02 + posFwd * 0.105 - backAmt * 0.055;
    const earY = 0.31 + posFwd * 0.035 + breath;

    lm[0] = { x: earX + 0.065, y: earY + 0.015, z: 0, visibility: 0.96 };
    lm[7] = { x: earX - 0.01, y: earY, z: 0.1, visibility: 0.2 };
    lm[8] = { x: earX, y: earY, z: 0, visibility: 0.98 };
    lm[11] = { x: shX - 0.025, y: shY, z: 0.25, visibility: 0.35 };
    lm[12] = { x: shX, y: shY, z: 0, visibility: 0.98 };
    lm[24] = { x: hipX, y: hipY, z: 0, visibility: 0.92 };

    worldLm[11] = { x: -0.02, y: 0.0, z: 0.18, visibility: 0.35 };
    worldLm[12] = { x: 0.02, y: 0.0, z: -0.18, visibility: 0.98 };
    worldLm[0] = { x: 0.12, y: -0.24, z: -0.05, visibility: 0.96 };
  }

  return { landmarks: lm, worldLandmarks: worldLm };
}

// --- Canvas Rendering ---
function renderStage(lm, evalResult) {
  const w = dom.canvas.width;
  const h = dom.canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Compute aspect-preserving draw rect first so video & skeleton share exact geometry
  let drawX = 0;
  let drawY = 0;
  let drawW = w;
  let drawH = h;
  if (state.source === 'camera' && dom.video.videoWidth > 0 && dom.video.videoHeight > 0) {
    const vw = dom.video.videoWidth;
    const vh = dom.video.videoHeight;
    if (vw !== state.lastVideoW || vh !== state.lastVideoH) {
      state.lastVideoW = vw;
      state.lastVideoH = vh;
      syncStageAspectToVideo(vw, vh);
    }
    const videoRatio = vw / vh;
    const canvasRatio = w / h;
    if (canvasRatio > videoRatio) {
      drawH = h;
      drawW = h * videoRatio;
      drawX = (w - drawW) / 2;
    } else {
      drawW = w;
      drawH = w / videoRatio;
      drawY = (h - drawH) / 2;
    }
  }

  const mirrorCamera = shouldMirrorCamera();
  if (state.source === 'camera' && !state.skeletonOnly && dom.video.readyState >= 2) {
    ctx.fillStyle = '#111614';
    ctx.fillRect(0, 0, w, h);
    ctx.save();
    if (mirrorCamera) {
      ctx.translate(drawX * 2 + drawW, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(dom.video, drawX, drawY, drawW, drawH);
    ctx.restore();
    ctx.fillStyle = 'rgba(14, 19, 17, 0.14)';
    ctx.fillRect(drawX, drawY, drawW, drawH);
  } else {
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, '#19221f');
    grad.addColorStop(1, '#111614');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    const step = 40;
    for (let x = step; x < w; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = step; y < h; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    if (state.source === 'demo' && state.activeView === 'side') {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(w * 0.56, h * 0.74);
      ctx.lineTo(w * 0.9, h * 0.74);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(w * 0.68, h * 0.74);
      ctx.lineTo(w * 0.78, h * 0.74);
      ctx.lineTo(w * 0.82, h * 0.54);
      ctx.stroke();
    }
  }

  if (!lm) return;

  const score = evalResult?.score ?? 85;
  const strokeColor = score >= 80 ? '#4ca893' : score >= 55 ? '#e09a45' : '#e06a5a';

  const toPx = (pt) => {
    return {
      x: drawX + (mirrorCamera ? 1 - pt.x : pt.x) * drawW,
      y: drawY + pt.y * drawH,
    };
  };

  if (state.activeView === 'side') {
    const rightVis = (lm[8]?.visibility ?? 0) + (lm[12]?.visibility ?? 0);
    const leftVis = (lm[7]?.visibility ?? 0) + (lm[11]?.visibility ?? 0);
    const sh = toPx(leftVis > rightVis ? lm[11] : lm[12]);
    const ear = toPx(leftVis > rightVis ? lm[7] : lm[8]);
    const hip = toPx(leftVis > rightVis ? lm[23] : lm[24]);

    ctx.save();
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = 'rgba(76, 168, 147, 0.5)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sh.x, sh.y - h * 0.32);
    ctx.lineTo(sh.x, sh.y + h * 0.38);
    ctx.stroke();
    ctx.restore();

    if (evalResult?.isForwardHead) {
      ctx.save();
      ctx.strokeStyle = '#e06a5a';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(sh.x, ear.y);
      ctx.lineTo(ear.x, ear.y);
      ctx.stroke();
      ctx.fillStyle = '#e06a5a';
      ctx.font = '600 12px Satoshi, sans-serif';
      ctx.fillText('Forward', (sh.x + ear.x) / 2 - 22, ear.y - 10);
      ctx.restore();
    }

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(hip.x, hip.y);
    ctx.lineTo(sh.x, sh.y);
    ctx.lineTo(ear.x, ear.y);
    ctx.stroke();

    if (state.source === 'demo' || state.skeletonOnly) {
      const fDir = evalResult?.facingDir ?? 1;
      ctx.strokeStyle = 'rgba(255,255,255,0.22)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ear.x + 12 * fDir, ear.y - 4, 28, 0, Math.PI * 2);
      ctx.stroke();
    }

    [hip, sh, ear].forEach((pt) => {
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    });
  } else {
    const nose = toPx(lm[0]);
    const lEye = lm[2] ? toPx(lm[2]) : null;
    const rEye = lm[5] ? toPx(lm[5]) : null;
    const lEar = toPx(lm[7]);
    const rEar = toPx(lm[8]);
    const lSh = toPx(lm[11]);
    const rSh = toPx(lm[12]);
    const lElb = lm[13] && (lm[13].visibility ?? 0) > 0.35 ? toPx(lm[13]) : null;
    const rElb = lm[14] && (lm[14].visibility ?? 0) > 0.35 ? toPx(lm[14]) : null;
    const shMid = { x: (lSh.x + rSh.x) / 2, y: (lSh.y + rSh.y) / 2 };

    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(76, 168, 147, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lSh.x - 24, shMid.y);
    ctx.lineTo(rSh.x + 24, shMid.y);
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(lSh.x, lSh.y);
    ctx.lineTo(rSh.x, rSh.y);
    ctx.moveTo(shMid.x, shMid.y);
    ctx.lineTo(nose.x, nose.y);
    if (lElb) {
      ctx.moveTo(lSh.x, lSh.y);
      ctx.lineTo(lElb.x, lElb.y);
    }
    if (rElb) {
      ctx.moveTo(rSh.x, rSh.y);
      ctx.lineTo(rElb.x, rElb.y);
    }
    ctx.stroke();

    // Draw subtle armpit / upper-ribcage anchor points when upper arms are visible
    if (lElb && rElb) {
      const lPit = { x: lSh.x + (lElb.x - lSh.x) * 0.32 + (rSh.x - lSh.x) * 0.08, y: lSh.y + (lElb.y - lSh.y) * 0.35 };
      const rPit = { x: rSh.x + (rElb.x - rSh.x) * 0.32 - (rSh.x - lSh.x) * 0.08, y: rSh.y + (rElb.y - rSh.y) * 0.35 };
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(lPit.x, lPit.y);
      ctx.lineTo(rPit.x, rPit.y);
      ctx.stroke();
      ctx.restore();
      [lElb, rElb].forEach((pt) => {
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 2;
        ctx.stroke();
      });
    }

    const lEyeVisible = Boolean(lm[2] && (lm[2].visibility ?? 0.6) > EYE_VIS_MIN);
    const rEyeVisible = Boolean(lm[5] && (lm[5].visibility ?? 0.6) > EYE_VIS_MIN);
    const rollAbs = Math.abs(evalResult?.rollDelta ?? 0);
    const tiltColor =
      rollAbs <= HEAD_ROLL_DEADZONE_DEG ? 'rgba(180, 214, 204, 0.85)' : rollAbs <= 7 ? '#e09a45' : '#e06a5a';
    const drawEye = (eyePt, visible) => {
      if (!eyePt || !visible) return;
      ctx.save();
      ctx.strokeStyle = tiltColor;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(nose.x, nose.y);
      ctx.lineTo(eyePt.x, eyePt.y);
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(eyePt.x, eyePt.y, 4.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };
    drawEye(lEye, lEyeVisible);
    drawEye(rEye, rEyeVisible);

    const overlayOnly = !(state.source === 'demo' || state.skeletonOnly);
    const drawLm = lm.map((pt) => {
      if (!pt) return pt;
      const px = toPx(pt);
      return { x: px.x, y: px.y, visibility: pt.visibility };
    });
    const outline = computeHeadOutline(drawLm, state.headOutlineSmooth) || {
      cx: nose.x,
      cy: nose.y,
      rx: 36,
      ry: 46,
      rotation: 0,
    };
    state.headOutlineSmooth = outline;
    const headCx = outline.cx;
    const headCy = outline.cy;
    const rx = outline.rx;
    const ry = outline.ry;
    const headRollRad = outline.rotation;

    ctx.save();
    ctx.strokeStyle = evalResult?.isForwardHead
      ? 'rgba(224, 106, 90, 0.65)'
      : overlayOnly
      ? 'rgba(255,255,255,0.28)'
      : 'rgba(255,255,255,0.22)';
    ctx.lineWidth = evalResult?.isForwardHead ? 2.5 : overlayOnly ? 1.6 : 2;
    ctx.beginPath();
    ctx.ellipse(headCx, headCy, rx, ry, headRollRad, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    if (state.source === 'demo' || state.skeletonOnly) {
      const shSpanPx = Math.max(8, Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y));
      const earSpanPx = Math.max(8, Math.hypot(rEar.x - lEar.x, rEar.y - lEar.y));
      const baseRatio = state.baseline.front?.headToShoulderRatio ?? earSpanPx / shSpanPx;
      const sizeScale = (baseRatio * shSpanPx) / earSpanPx;
      const baseRx = rx * sizeScale;
      const baseRy = ry * sizeScale;
      const shoulderRoll = Math.atan2(rSh.y - lSh.y, rSh.x - lSh.x);
      const baseRoll = shoulderRoll + ((state.baseline.front?.headTiltDeg ?? 0) * Math.PI) / 180;

      ctx.save();
      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.ellipse(headCx, headCy, baseRx, baseRy, baseRoll, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      const pitchDelta = evalResult?.pitchDelta ?? 0;
      const outerRx = Math.max(rx, baseRx);
      const outerRy = Math.max(ry, baseRy);
      const barH = Math.max(36, outerRy * 1.35);
      const barW = 5;
      const barX = headCx + outerRx + 12;
      const barY = headCy - barH / 2;
      ctx.save();
      ctx.fillStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.fillRect(barX, barY, barW, barH);
      const midY = barY + barH / 2;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(barX - 2, midY);
      ctx.lineTo(barX + barW + 2, midY);
      ctx.stroke();
      const pitchFill = clamp(pitchDelta / 0.45, -1, 1);
      if (Math.abs(pitchFill) > 0.04) {
        const fillH = Math.max(3, Math.abs(pitchFill) * (barH / 2));
        ctx.fillStyle = pitchFill > 0.28 ? '#e09a45' : 'rgba(76, 168, 147, 0.9)';
        if (pitchFill > 0) ctx.fillRect(barX, midY, barW, fillH);
        else ctx.fillRect(barX, midY - fillH, barW, fillH);
      }
      ctx.restore();
    }

    [lSh, rSh, nose].forEach((pt) => {
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    });
  }
}

// --- Landmark EMA Smoothing (Eliminates Skeleton & Score Jitter) ---
function smoothLandmarks(raw, prev, alpha = 0.28) {
  if (!raw) return null;
  if (!prev || prev.length !== raw.length) {
    return raw.map((p) => ({ x: p.x, y: p.y, z: p.z ?? 0, visibility: p.visibility ?? 0.9 }));
  }
  return raw.map((p, i) => {
    const q = prev[i];
    return {
      x: q.x + (p.x - q.x) * alpha,
      y: q.y + (p.y - q.y) * alpha,
      z: q.z + ((p.z ?? 0) - q.z) * alpha,
      visibility: p.visibility ?? q.visibility ?? 0.9,
    };
  });
}

// --- UI Sync (Calm Pacing + State Hysteresis) ---
function updateMetricsUI(evalResult, nowMs = performance.now()) {
  if (!evalResult) return;

  if (evalResult.cantJudge || evalResult.score === null) {
    state.liveScore = null;
    state.postureState = 'idle';
    state.primaryIssue = evalResult.issue;
    state.signals = evalResult.signals;
    state.cantJudge = true;
    if (nowMs - state.lastUiUpdateAt < 165) return;
    state.lastUiUpdateAt = nowMs;
    dom.scoreRingArc.style.strokeDashoffset = String(RING_CIRCUMFERENCE);
    dom.scoreRingArc.style.stroke = 'var(--color-text-muted)';
    dom.liveScoreNum.textContent = '--';
    dom.liveScoreHeadline.textContent = "Can't judge";
    dom.liveScoreTip.textContent = evalResult.cue;
    dom.hudDot.className = 'hud-dot idle';
    dom.hudStatusText.textContent = "Can't judge";
    dom.stageCueBanner.classList.add('hidden');
    dom.hudCalibChip.textContent = "Can't judge";
    evalResult.signals.forEach((sig, i) => {
      const refs = [
        [dom.sig1Name, dom.sig1Val, dom.sig1Bar],
        [dom.sig2Name, dom.sig2Val, dom.sig2Bar],
        [dom.sig3Name, dom.sig3Val, dom.sig3Bar],
      ];
      const [nEl, vEl, bEl] = refs[i];
      nEl.textContent = sig.name;
      vEl.textContent = sig.label;
      bEl.style.width = '0%';
      bEl.style.backgroundColor = 'var(--color-text-muted)';
    });
    dom.kpiStateBadge.className = 'status-badge idle';
    dom.kpiStateBadge.textContent = "Can't judge";
    return;
  }

  state.cantJudge = false;
  state.liveScore =
    state.liveScore === null
      ? evalResult.score
      : state.liveScore * 0.91 + evalResult.score * 0.09;

  const rounded = Math.round(state.liveScore);

  // Hysteresis prevents rapid flicker when hovering near 80 or 55
  let pState = state.postureState;
  if (pState === 'idle') {
    pState = rounded >= 80 ? 'aligned' : rounded >= 55 ? 'drift' : 'slouch';
  } else if (pState === 'aligned') {
    if (rounded < 54) pState = 'slouch';
    else if (rounded < 78) pState = 'drift';
  } else if (pState === 'drift') {
    if (rounded >= 83) pState = 'aligned';
    else if (rounded < 54) pState = 'slouch';
  } else if (pState === 'slouch') {
    if (rounded >= 83) pState = 'aligned';
    else if (rounded >= 60) pState = 'drift';
  }

  state.postureState = pState;
  state.primaryIssue = evalResult.issue;
  state.signals = evalResult.signals;

  // Pace DOM repaints to ~6 Hz (every 165ms) so digits & bars glide calmly
  if (nowMs - state.lastUiUpdateAt < 165) return;
  state.lastUiUpdateAt = nowMs;

  const offset = RING_CIRCUMFERENCE * (1 - rounded / 100);
  dom.scoreRingArc.style.strokeDashoffset = offset.toFixed(2);
  dom.scoreRingArc.style.stroke =
    pState === 'aligned'
      ? 'var(--color-aligned)'
      : pState === 'drift'
      ? 'var(--color-drift)'
      : 'var(--color-slouch)';

  dom.liveScoreNum.textContent = String(rounded);
  dom.liveScoreHeadline.textContent =
    pState === 'aligned'
      ? 'Aligned & Open'
      : pState === 'drift'
      ? `Drifting — ${evalResult.issue}`
      : `Slouching — ${evalResult.issue}`;
  dom.liveScoreTip.textContent = evalResult.cue;

  dom.hudDot.className = `hud-dot ${pState}`;
  const viewTag = state.activeView === 'front' ? 'Front' : 'Side';
  dom.hudStatusText.textContent =
    state.source === 'demo' ? `Demo (${viewTag}) • ${rounded}/100` : `Live (${viewTag}) • ${rounded}/100`;

  dom.stageCueBanner.classList.remove('hidden', 'drift', 'slouch');
  if (pState !== 'aligned' && !evalResult.cantJudge) dom.stageCueBanner.classList.add(pState);
  else if (pState === 'aligned') dom.stageCueBanner.classList.add('hidden');
  dom.stageCueText.textContent = evalResult.cue;

  if (pState === 'slouch' && state.slouchStreakSec > 0.5) {
    const remaining = Math.max(0, Math.ceil(state.alerts.graceSec - state.slouchStreakSec));
    dom.stageCueTimer.textContent = remaining > 0 ? `Alert in ${remaining}s` : 'Alert active';
  } else {
    dom.stageCueTimer.textContent = '';
  }

  const refs = [
    [dom.sig1Name, dom.sig1Val, dom.sig1Bar],
    [dom.sig2Name, dom.sig2Val, dom.sig2Bar],
    [dom.sig3Name, dom.sig3Val, dom.sig3Bar],
  ];
  evalResult.signals.forEach((sig, i) => {
    const [nEl, vEl, bEl] = refs[i];
    nEl.textContent = sig.name;
    vEl.textContent = sig.label;
    bEl.style.width = `${Math.round(sig.pct)}%`;
    bEl.style.backgroundColor =
      sig.pct >= 78
        ? 'var(--color-aligned)'
        : sig.pct >= 52
        ? 'var(--color-drift)'
        : 'var(--color-slouch)';
  });

  const adjusting = Boolean(evalResult.adjusting || state.positionAdjusting);
  const lowConfidence = Boolean(evalResult.lowConfidence || state.lowConfidence);
  dom.kpiStateBadge.className = `status-badge ${adjusting || lowConfidence ? 'idle' : pState}`;
  dom.kpiStateBadge.textContent = adjusting
    ? 'Adjusting'
    : lowConfidence
    ? 'Low confidence'
    : pState === 'aligned'
    ? 'Aligned'
    : pState === 'drift'
    ? 'Drifting'
    : 'Slouching';

  const avg = state.scoreCount > 0 ? Math.round(state.scoreSum / state.scoreCount) : rounded;
  dom.kpiAvgScore.textContent = String(avg);
  dom.kpiScoreSub.textContent = state.decisionModel[state.activeView]
    ? `2-pose model (${state.activeView})`
    : state.baseline[state.activeView]
    ? `Calibrated (${state.activeView})`
    : `Auto-adaptive (${state.activeView})`;

  const alignedPct =
    state.activeSeconds > 0
      ? Math.round((state.alignedSeconds / state.activeSeconds) * 100)
      : 100;
  dom.kpiAlignedPct.textContent = `${alignedPct}%`;
  dom.kpiAlignedTime.textContent = `${formatDuration(state.activeSeconds)} active`;

  dom.kpiAlertCount.textContent = String(state.alertCount);
  if (state.recoverySamples.length > 0) {
    const avgRec =
      state.recoverySamples.reduce((a, b) => a + b, 0) / state.recoverySamples.length;
    dom.kpiRecoverySub.textContent = `Avg fix ${avgRec.toFixed(1)}s`;
  } else {
    dom.kpiRecoverySub.textContent = state.episodes.length ? 'Tracking recovery' : 'No episodes yet';
  }

  if (rounded >= 78) {
    dom.kpiBreathingStatus.textContent = 'Open';
    dom.kpiBreathingSub.textContent = 'Chest & neck look open';
  } else if (rounded >= 55) {
    dom.kpiBreathingStatus.textContent = 'Mild';
    dom.kpiBreathingSub.textContent = 'Slightly closed in';
  } else {
    dom.kpiBreathingStatus.textContent = 'Tight';
    dom.kpiBreathingSub.textContent = 'Chest & neck look closed';
  }
}

function renderEpisodeLog() {
  if (state.episodes.length === 0) {
    dom.episodeLogBody.innerHTML =
      '<tr><td colspan="4" class="empty-log">No slouch episodes logged yet. Start tracking to record session history.</td></tr>';
    return;
  }

  dom.episodeLogBody.innerHTML = state.episodes
    .slice(0, 25)
    .map(
      (ep) => `
      <tr>
        <td>${ep.time}</td>
        <td>${ep.cause}</td>
        <td>${ep.minScore}</td>
        <td>${ep.durationSec}s</td>
      </tr>
    `
    )
    .join('');
}

// --- 1-Second Session Accounting & Alert Logic ---
function handleSecondTick(nowMs) {
  if (
    state.isAway ||
    state.liveScore === null ||
    (state.source === 'camera' && state.lastPersonSeenAt > 0 && nowMs - state.lastPersonSeenAt > 650)
  ) {
    return;
  }

  state.activeSeconds += 1;
  state.scoreSum += state.liveScore;
  state.scoreCount += 1;
  if (state.liveScore >= 75) state.alignedSeconds += 1;

  pushTimelinePoint(state.liveScore);

  if (state.postureState === 'slouch' && !state.positionAdjusting && !state.lowConfidence) {
    state.slouchStreakSec += 1;

    if (!state.activeEpisode) {
      state.activeEpisode = {
        startedAt: nowMs,
        time: formatClock(new Date()),
        cause: state.primaryIssue || 'Slouch',
        minScore: Math.round(state.liveScore),
      };
    } else {
      state.activeEpisode.minScore = Math.min(
        state.activeEpisode.minScore,
        Math.round(state.liveScore)
      );
    }

    const cooldownPassed = (nowMs - state.lastAlertAt) / 1000 >= state.alerts.cooldownSec;
    if (state.slouchStreakSec >= state.alerts.graceSec && cooldownPassed) {
      triggerPostureAlert(state.primaryIssue, false);
    }
  } else {
    if (state.activeEpisode) {
      const dur = Math.max(1, Math.round((nowMs - state.activeEpisode.startedAt) / 1000));
      if (dur >= 2) {
        state.episodes.unshift({
          time: state.activeEpisode.time,
          cause: state.activeEpisode.cause,
          minScore: state.activeEpisode.minScore,
          durationSec: dur,
        });
        state.recoverySamples.push(dur);
        renderEpisodeLog();
      }
      state.activeEpisode = null;
    }
    state.slouchStreakSec = 0;
  }
}

// --- Off-Screen Detection & Multi-Person Primary Subject Lock ---
function isPersonInFrame(lm) {
  if (!lm || lm.length < 13) return false;
  const nose = lm[0];
  const lEar = lm[7];
  const rEar = lm[8];
  const lSh = lm[11];
  const rSh = lm[12];

  const inBounds = (p) =>
    p &&
    (p.visibility ?? 0.9) >= 0.35 &&
    p.x >= 0.01 &&
    p.x <= 0.99 &&
    p.y >= 0.01 &&
    p.y <= 0.99;

  const hasHead = inBounds(nose) || inBounds(lEar) || inBounds(rEar);
  const hasShoulder = inBounds(lSh) || inBounds(rSh);
  if (!hasHead || !hasShoulder) return false;

  const headPt = inBounds(nose) ? nose : inBounds(lEar) ? lEar : rEar;
  const shX =
    inBounds(lSh) && inBounds(rSh) ? (lSh.x + rSh.x) / 2 : inBounds(lSh) ? lSh.x : rSh.x;
  const shY =
    inBounds(lSh) && inBounds(rSh) ? (lSh.y + rSh.y) / 2 : inBounds(lSh) ? lSh.y : rSh.y;
  const shW = inBounds(lSh) && inBounds(rSh) ? Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y) : 0;
  const headToSh = Math.hypot(headPt.x - shX, headPt.y - shY);
  const scale = Math.max(shW, headToSh);

  // Reject tiny far-away background figures (< 4% of frame)
  return scale >= 0.04;
}

function extractSubjectDescriptor(lm) {
  const nose = lm[0];
  const lSh = lm[11];
  const rSh = lm[12];
  const lVis = (lSh?.visibility ?? 0.9) >= 0.35;
  const rVis = (rSh?.visibility ?? 0.9) >= 0.35;
  const cx = lVis && rVis ? (lSh.x + rSh.x) / 2 : lVis ? lSh.x : rVis ? rSh.x : nose.x;
  const cy = lVis && rVis ? (lSh.y + rSh.y) / 2 : lVis ? lSh.y : rVis ? rSh.y : nose.y;
  const shW = lVis && rVis ? Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y) : 0;
  const headToSh = nose ? Math.hypot(nose.x - cx, nose.y - cy) : 0;
  return { cx, cy, scale: Math.max(shW, headToSh) };
}

function selectPrimaryPose(allLandmarks, allWorldLandmarks) {
  if (!allLandmarks || allLandmarks.length === 0) return null;

  let bestIdx = -1;
  let bestScore = -Infinity;
  let bestDesc = null;

  for (let i = 0; i < allLandmarks.length; i++) {
    const lm = allLandmarks[i];
    if (!isPersonInFrame(lm)) continue;
    const desc = extractSubjectDescriptor(lm);

    // Prefer the largest (closest foreground) and most centered person
    let rank = desc.scale * 2.4 - Math.hypot(desc.cx - 0.5, desc.cy - 0.48) * 0.6;

    // Strong continuity bonus to stay locked onto the main person when others enter frame
    if (state.primarySubject) {
      const dist = Math.hypot(
        desc.cx - state.primarySubject.cx,
        desc.cy - state.primarySubject.cy
      );
      const scaleDiff = Math.abs(desc.scale - state.primarySubject.scale);
      rank += Math.max(0, 1.45 - dist * 3.0 - scaleDiff * 2.0);
    }

    if (rank > bestScore) {
      bestScore = rank;
      bestIdx = i;
      bestDesc = desc;
    }
  }

  if (bestIdx === -1) return null;

  if (!state.primarySubject) {
    state.primarySubject = bestDesc;
  } else {
    state.primarySubject = {
      cx: state.primarySubject.cx * 0.8 + bestDesc.cx * 0.2,
      cy: state.primarySubject.cy * 0.8 + bestDesc.cy * 0.2,
      scale: state.primarySubject.scale * 0.8 + bestDesc.scale * 0.2,
    };
  }

  return {
    landmarks: allLandmarks[bestIdx],
    worldLandmarks: allWorldLandmarks?.[bestIdx] || null,
  };
}

function enterAwayState(nowMs) {
  if (state.isAway) return;
  state.isAway = true;
  state.awaySinceAt = nowMs;
  state.returnFrames = 0;
  state.slouchStreakSec = 0;
  state.activeEpisode = null;
  state.smoothedLm = null;
  state.smoothedWorldLm = null;
  state.primarySubject = null;

  dom.stageCueBanner.classList.add('hidden');
  dom.hudDot.className = 'hud-dot';
  dom.hudStatusText.textContent = 'Away — Auto-Paused';
  dom.liveScoreHeadline.textContent = 'Off-Screen · Paused';
  dom.liveScoreTip.textContent =
    'Step back into view to automatically resume tracking. Away time is not counted against your score.';
  dom.kpiStateBadge.textContent = 'Away';
  dom.kpiStateBadge.className = 'status-badge idle';
}

function exitAwayState() {
  if (!state.isAway) return;
  state.isAway = false;
  state.returnFrames = 0;
  state.smoothedLm = null;
  state.smoothedWorldLm = null;
  state.liveScore = null;
  state.slouchStreakSec = 0;
  state.lastUiUpdateAt = 0;
  showToast('Back in frame — tracking resumed');
}

// --- Main Tracking Loop ---
function tick(nowMs) {
  if (state.source === 'idle') return;
  state.rafId = requestAnimationFrame(tick);
  if (state.paused) return;

  let landmarks = null;
  let worldLandmarks = null;

  if (state.source === 'demo') {
    const frame = generateDemoFrame(nowMs / 1000);
    landmarks = frame.landmarks;
    worldLandmarks = frame.worldLandmarks;
  } else if (state.source === 'camera' && state.poseLandmarker && dom.video.readyState >= 2) {
    if (dom.video.currentTime !== state.lastVideoTime) {
      state.lastVideoTime = dom.video.currentTime;
      const result = state.poseLandmarker.detectForVideo(dom.video, nowMs);
      const picked = selectPrimaryPose(result?.landmarks, result?.worldLandmarks);
      if (picked) {
        landmarks = picked.landmarks;
        worldLandmarks = picked.worldLandmarks;
      }
    } else {
      return;
    }
  }

  if (landmarks) {
    state.lastPersonSeenAt = nowMs;
    if (state.isAway) {
      state.returnFrames += 1;
      renderStage(null, null);
      if (state.returnFrames < 6) {
        return;
      }
      exitAwayState();
    }

    // Smooth 2D & 3D landmarks with EMA so both skeleton & metrics stay butter-smooth
    state.smoothedLm = smoothLandmarks(landmarks, state.smoothedLm, 0.28);
    state.smoothedWorldLm = worldLandmarks
      ? smoothLandmarks(worldLandmarks, state.smoothedWorldLm, 0.24)
      : null;

    updateActiveViewFromClassifier(state.smoothedLm, state.smoothedWorldLm);
    maybeRunDepthEstimate(nowMs, state.smoothedLm);

    const evalRes = evaluatePosture(state.smoothedLm, state.smoothedWorldLm, nowMs);
    if (evalRes) {
      updateMetricsUI(evalRes, nowMs);
    }
    renderStage(state.smoothedLm, evalRes);
  } else if (state.source === 'camera') {
    // Person left the frame — keep video live without stale skeleton and auto-pause cleanly
    renderStage(null, null);
    state.returnFrames = 0;
    state.slouchStreakSec = 0;
    if (!state.isAway) {
      if (state.lastPersonSeenAt === 0 || nowMs - state.lastPersonSeenAt >= 1000) {
        enterAwayState(nowMs);
      }
    }
  }

  if (nowMs - state.lastSampleTime >= 1000) {
    state.lastSampleTime = nowMs;
    handleSecondTick(nowMs);
  }
}

// --- MediaPipe Loader ---
async function ensurePoseLandmarker() {
  if (state.poseLandmarker) return state.poseLandmarker;
  if (state.modelLoading) return null;

  state.modelLoading = true;
  dom.fpsReadout.textContent = 'Loading local MediaPipe Pose model...';

  try {
    const visionModule = await import(MEDIAPIPE_CDN);
    const { FilesetResolver, PoseLandmarker } = visionModule;
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);

    try {
      state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numPoses: 3,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    } catch {
      state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses: 3,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    }

    dom.fpsReadout.textContent = 'Engine: MediaPipe Pose 3D (Local WASM)';
    return state.poseLandmarker;
  } catch (err) {
    dom.fpsReadout.textContent = 'Model load failed — Demo Mode available';
    showToast('Could not load local vision model. Try Demo Mode.');
    throw err;
  } finally {
    state.modelLoading = false;
  }
}

// --- Session Start / Stop ---
function syncStageAspectToVideo(vw, vh) {
  const wrap = dom.canvas.parentElement;
  if (!wrap || !vw || !vh) return;
  wrap.style.aspectRatio = `${vw} / ${vh}`;
  syncCanvasSize();
}

function syncCanvasSize() {
  const wrap = dom.canvas.parentElement;
  if (!wrap) return;
  const rect = wrap.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const nextW = Math.round(rect.width * dpr);
  const nextH = Math.round(rect.height * dpr);
  if (dom.canvas.width !== nextW || dom.canvas.height !== nextH) {
    dom.canvas.width = nextW;
    dom.canvas.height = nextH;
  }
}

function setControlsActive(active) {
  dom.pauseBtn.disabled = !active;
  dom.stopBtn.disabled = !active;
  dom.stageEmpty.classList.toggle('hidden', active);
}

function cameraIsMirrored() {
  return state.cameraFacing !== 'environment';
}

function shouldMirrorCamera() {
  return state.source === 'camera' && cameraIsMirrored();
}

function syncCameraFacingFromTrack() {
  const track = state.stream?.getVideoTracks?.()[0];
  const reported = track?.getSettings?.().facingMode;
  if (reported === 'environment' || reported === 'user') state.cameraFacing = reported;
  dom.video.classList.toggle('no-mirror', !cameraIsMirrored());
  if (dom.cameraFacingBtn) {
    const rear = state.cameraFacing === 'environment';
    dom.cameraFacingBtn.textContent = rear ? 'Front camera' : 'Rear camera';
    dom.cameraFacingBtn.setAttribute('aria-pressed', String(rear));
    dom.cameraFacingBtn.setAttribute('aria-label', rear ? 'Switch to front camera' : 'Switch to rear camera');
  }
}

function cameraConstraints(facing) {
  return {
    video: {
      facingMode: facing === 'environment' ? { ideal: 'environment' } : 'user',
      width: { ideal: 960 },
      height: { ideal: 600 },
    },
    audio: false,
  };
}

async function openCameraStream(facing) {
  const stream = await navigator.mediaDevices.getUserMedia(cameraConstraints(facing));
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  state.stream = stream;
  state.cameraFacing = facing;
  dom.video.srcObject = stream;
  await dom.video.play();
  syncCameraFacingFromTrack();
  state.lastVideoW = 0;
  state.lastVideoH = 0;
  return stream;
}

function syncLockBaselineButton() {
  if (!dom.lockBaselineBtn) return;
  const locked = !state.autoAdapt;
  dom.lockBaselineBtn.setAttribute('aria-pressed', String(locked));
  dom.lockBaselineBtn.textContent = locked ? 'Baseline locked' : 'Lock baseline';
}

function requestRecalibrate() {
  const view = state.activeView;
  state.baseline[view] = null;
  state.decisionModel[view] = null;
  state.initAssessSamples[view] = [];
  state.rollingHistory[view] = [];
  state.shiftSamples = [];
  state.shiftMisses = 0;
  state.lastAnchor = null;
  state.depthBaselineSamples = [];
  state.positionAdjusting = false;
  state.suggestRecalibrate = false;
  state.pendingRecalibrate = true;
  updateViewBadges();
  showToast(
    state.source === 'idle'
      ? 'Recalibrate armed — sit upright when you start the camera'
      : 'Recalibrating from your most upright frames'
  );
}

async function startCamera() {
  stopTracking();
  dom.startCameraBtn.disabled = true;
  dom.startCameraBtn.textContent = 'Starting...';

  try {
    if (state.alerts.notif && 'Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission().then((perm) => {
        if (perm !== 'granted') {
          state.alerts.notif = false;
          dom.toggleNotif.checked = false;
        }
      }).catch(() => {});
    }
    await ensurePoseLandmarker();
    await openCameraStream(state.cameraFacing);

    state.lastVideoW = 0;
    state.lastVideoH = 0;
    if (dom.video.videoWidth > 0 && dom.video.videoHeight > 0) {
      state.lastVideoW = dom.video.videoWidth;
      state.lastVideoH = dom.video.videoHeight;
      syncStageAspectToVideo(dom.video.videoWidth, dom.video.videoHeight);
    } else {
      syncCanvasSize();
    }
    state.source = 'camera';
    state.paused = false;
    state.lastSampleTime = performance.now();
    syncCameraFacingFromTrack();
    dom.demoStrip.classList.add('hidden');
    setControlsActive(true);
    updateViewBadges();
    state.rafId = requestAnimationFrame(tick);
    showToast('Camera active — auto-detecting angle & adapting locally');
  } catch {
    showToast('Camera access unavailable or denied. Use Live Demo to test.');
  } finally {
    dom.startCameraBtn.disabled = false;
    dom.startCameraBtn.innerHTML =
      '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg> Start Camera';
  }
}

function startDemo() {
  stopTracking();
  syncCanvasSize();
  state.source = 'demo';
  state.paused = false;
  state.lastSampleTime = performance.now();
  dom.demoStrip.classList.remove('hidden');
  setControlsActive(true);
  dom.fpsReadout.textContent = 'Engine: Auto-Adaptive Biomechanical Demo';
  updateViewBadges();
  state.rafId = requestAnimationFrame(tick);
}

function stopTracking() {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  dom.video.srcObject = null;
  state.lastVideoW = 0;
  state.lastVideoH = 0;
  state.smoothedLm = null;
  state.smoothedWorldLm = null;
  state.isAway = false;
  state.lastPersonSeenAt = 0;
  state.awaySinceAt = 0;
  state.returnFrames = 0;
  state.primarySubject = null;
  state.downwardPitchSince = null;
  if (dom.canvas.parentElement) dom.canvas.parentElement.style.aspectRatio = '';
  state.source = 'idle';
  state.paused = false;
  dom.stageCueBanner.classList.add('hidden');
  dom.demoStrip.classList.add('hidden');
  dom.pauseBtn.textContent = 'Pause';
  dom.hudDot.className = 'hud-dot idle';
  dom.hudStatusText.textContent = 'Standby';
  setControlsActive(false);
  updateViewBadges();
  ctx.clearRect(0, 0, dom.canvas.width, dom.canvas.height);
}

function resetSession() {
  state.activeSeconds = 0;
  state.alignedSeconds = 0;
  state.scoreSum = 0;
  state.scoreCount = 0;
  state.alertCount = 0;
  state.recoverySamples = [];
  state.episodes = [];
  state.activeEpisode = null;
  state.slouchStreakSec = 0;
  state.timelineLabels = [];
  state.timelineScores = [];
  state.history = [];
  state.timelineLive = true;
  state.timelineEndIdx = 0;
  state.liveScore = null;
  if (dom.timelineScrubber) dom.timelineScrubber.value = '1000';
  renderTimelineWindow();

  dom.kpiAvgScore.textContent = '--';
  dom.kpiAlignedPct.textContent = '--';
  dom.kpiAlignedTime.textContent = '0m 00s active';
  dom.kpiAlertCount.textContent = '0';
  dom.kpiRecoverySub.textContent = 'No episodes yet';
  dom.kpiBreathingStatus.textContent = '--';
  dom.kpiBreathingSub.textContent = 'Posture estimate';
  dom.kpiStateBadge.className = 'status-badge idle';
  dom.kpiStateBadge.textContent = state.source === 'idle' ? 'Idle' : 'Tracking';
  renderEpisodeLog();
  showToast('Session analytics reset');
}

function exportCsv() {
  const rows = [
    ['Time', 'Detected View', 'Primary Cue', 'Lowest Score', 'Duration (s)'],
    ...state.episodes.map((e) => [e.time, state.facingLabel, e.cause, e.minScore, e.durationSec]),
  ];
  const csv = rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `aligned-posture-session-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showToast('Session CSV exported');
}

// --- Event Listeners ---
dom.themeToggleBtn.addEventListener('click', () => {
  state.theme = state.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', state.theme);
  dom.themeToggleBtn.setAttribute(
    'aria-label',
    `Switch to ${state.theme === 'dark' ? 'light' : 'dark'} mode`
  );
  dom.themeIcon.innerHTML =
    state.theme === 'dark'
      ? '<circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/>'
      : '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';
  updateChartTheme();
});

function setSettingsOpen(open) {
  dom.settingsDrawer.classList.toggle('hidden', !open);
  dom.settingsBackdrop.classList.toggle('hidden', !open);
  dom.settingsToggleBtn.setAttribute('aria-expanded', String(open));
}

dom.settingsToggleBtn.addEventListener('click', () => {
  const isOpen = !dom.settingsDrawer.classList.contains('hidden');
  setSettingsOpen(!isOpen);
});
dom.settingsCloseBtn.addEventListener('click', () => setSettingsOpen(false));
dom.settingsBackdrop.addEventListener('click', () => setSettingsOpen(false));
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !dom.settingsDrawer.classList.contains('hidden')) {
    setSettingsOpen(false);
  }
});

dom.privacyBlurBtn.addEventListener('click', () => {
  state.skeletonOnly = !state.skeletonOnly;
  dom.privacyBlurBtn.setAttribute('aria-pressed', String(state.skeletonOnly));
  showToast(state.skeletonOnly ? 'Skeleton-only privacy view enabled' : 'Video preview enabled');
});

dom.resetSessionBtn.addEventListener('click', resetSession);
dom.recalibrateBtn?.addEventListener('click', requestRecalibrate);
dom.lockBaselineBtn?.addEventListener('click', () => {
  state.autoAdapt = !state.autoAdapt;
  dom.toggleAutoAdapt.checked = state.autoAdapt;
  syncLockBaselineButton();
  showToast(state.autoAdapt ? 'Auto-recalibration on' : 'Baseline locked');
});
dom.cameraFacingBtn?.addEventListener('click', async () => {
  const next = state.cameraFacing === 'environment' ? 'user' : 'environment';
  if (state.source !== 'camera') {
    state.cameraFacing = next;
    syncCameraFacingFromTrack();
    showToast(next === 'environment' ? 'Rear camera will be used when you start' : 'Front camera will be used when you start');
    return;
  }
  dom.cameraFacingBtn.disabled = true;
  try {
    await openCameraStream(next);
    clearPostureReference();
    state.tunedAspect = null;
    syncCameraFacingFromTrack();
    showToast(state.cameraFacing === 'environment' ? 'Rear camera on — preview is not mirrored' : 'Front camera on — preview mirrored');
  } catch {
    showToast('Could not switch cameras on this device');
    syncCameraFacingFromTrack();
  } finally {
    dom.cameraFacingBtn.disabled = false;
  }
});
dom.startCameraBtn.addEventListener('click', startCamera);
dom.startDemoBtn.addEventListener('click', startDemo);

dom.pauseBtn.addEventListener('click', () => {
  state.paused = !state.paused;
  dom.pauseBtn.textContent = state.paused ? 'Resume' : 'Pause';
  dom.hudStatusText.textContent = state.paused ? 'Paused' : 'Tracking';
});

dom.stopBtn.addEventListener('click', stopTracking);

dom.demoStrip.querySelectorAll('[data-demo]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.demoPreset = btn.dataset.demo;
    dom.demoStrip.querySelectorAll('[data-demo]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b === btn));
    });
  });
});

dom.toggleAutoAdapt.addEventListener('change', (e) => {
  state.autoAdapt = e.target.checked;
  syncLockBaselineButton();
  showToast(state.autoAdapt ? 'Auto-recalibration on' : 'Baseline locked');
});

dom.toggleDepth.addEventListener('change', (e) => {
  state.depthEnabled = e.target.checked;
  if (state.depthEnabled) {
    initDepthWorker();
  } else {
    state.latestDepthGap = null;
    state.depthSmoothGap = null;
    state.lastDepthResultAt = 0;
    updateViewBadges();
    showToast('Switched back to fast 3D pose landmarks');
  }
});

dom.toggleAudio.addEventListener('change', (e) => {
  state.alerts.audio = e.target.checked;
});

dom.toggleVibrate.addEventListener('change', (e) => {
  state.alerts.vibrate = e.target.checked;
});

dom.toggleNotif.addEventListener('change', async (e) => {
  if (e.target.checked && 'Notification' in window) {
    try {
      const perm = await Notification.requestPermission();
      state.alerts.notif = perm === 'granted';
      if (perm !== 'granted') {
        e.target.checked = false;
        showToast('Browser notifications blocked by browser settings');
      } else {
        showToast('Browser notifications enabled');
      }
    } catch {
      e.target.checked = false;
      state.alerts.notif = false;
      showToast('Notifications unavailable in this embedded preview');
    }
  } else {
    state.alerts.notif = false;
  }
});

dom.graceSlider.addEventListener('input', (e) => {
  state.alerts.graceSec = Number(e.target.value);
  dom.graceVal.textContent = `${state.alerts.graceSec}s`;
});

dom.sensitivitySlider.addEventListener('input', (e) => {
  state.alerts.sensitivity = Number(e.target.value);
  dom.sensitivityVal.textContent =
    state.alerts.sensitivity === 1
      ? 'Gentle'
      : state.alerts.sensitivity === 3
      ? 'Strict'
      : 'Balanced';
});

function exportTimelineCsv() {
  if (state.history.length === 0) {
    showToast('No timeline data recorded yet');
    return;
  }
  const rows = [
    ['Timestamp (ISO)', 'Clock', 'Posture Score', 'Primary Issue', 'Camera View', 'Forward Head %', 'Shoulders & Chest %'],
    ...state.history.map((h) => [
      new Date(h.ts).toISOString(),
      formatClock(new Date(h.ts)),
      h.score,
      h.issue,
      h.view,
      h.forwardPct,
      h.shoulderPct,
    ]),
  ];
  const csv = rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `aligned-timeline-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showToast(`Timeline CSV downloaded (${state.history.length} samples)`);
}

function saveSessionJson() {
  if (state.history.length === 0 && state.episodes.length === 0) {
    showToast('No session data to save yet');
    return;
  }
  const payload = {
    version: 1,
    savedAt: new Date().toISOString(),
    stats: {
      activeSeconds: state.activeSeconds,
      alignedSeconds: state.alignedSeconds,
      scoreSum: state.scoreSum,
      scoreCount: state.scoreCount,
      alertCount: state.alertCount,
      recoverySamples: state.recoverySamples,
    },
    history: state.history,
    episodes: state.episodes,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `aligned-session-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  showToast('Session saved to JSON file');
}

function loadSessionJson(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const data = JSON.parse(String(reader.result || '{}'));
      if (!Array.isArray(data.history)) {
        showToast('Invalid session file');
        return;
      }
      state.history = data.history;
      state.episodes = Array.isArray(data.episodes) ? data.episodes : [];
      if (data.stats) {
        state.activeSeconds = Number(data.stats.activeSeconds) || state.history.length;
        state.alignedSeconds = Number(data.stats.alignedSeconds) || 0;
        state.scoreSum = Number(data.stats.scoreSum) || 0;
        state.scoreCount = Number(data.stats.scoreCount) || state.history.length;
        state.alertCount = Number(data.stats.alertCount) || 0;
        state.recoverySamples = Array.isArray(data.stats.recoverySamples) ? data.stats.recoverySamples : [];
      }
      state.timelineLive = false;
      state.timelineEndIdx = Math.max(0, state.history.length - 1);
      if (dom.timelineScrubber) dom.timelineScrubber.value = '1000';

      // Refresh KPI cards & episode log from loaded session
      const avg = state.scoreCount > 0 ? Math.round(state.scoreSum / state.scoreCount) : '--';
      const pct = state.activeSeconds > 0 ? `${Math.round((state.alignedSeconds / state.activeSeconds) * 100)}%` : '--';
      dom.kpiAvgScore.textContent = String(avg);
      dom.kpiAlignedPct.textContent = pct;
      dom.kpiAlignedTime.textContent = `${formatDuration(state.activeSeconds)} loaded`;
      dom.kpiAlertCount.textContent = String(state.alertCount);
      renderEpisodeLog();
      renderTimelineWindow();
      showToast(`Loaded session (${state.history.length} timeline points)`);
    } catch {
      showToast('Could not parse session JSON file');
    }
  };
  reader.readAsText(file);
}

dom.testAlertBtn.addEventListener('click', () => triggerPostureAlert('Test alert', true));
dom.exportCsvBtn.addEventListener('click', exportCsv);
function setExportMenuOpen(open) {
  dom.exportMenu.classList.toggle('hidden', !open);
  dom.exportMenuBtn.setAttribute('aria-expanded', String(open));
}

dom.exportMenuBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  const isOpen = !dom.exportMenu.classList.contains('hidden');
  setExportMenuOpen(!isOpen);
});

document.addEventListener('click', (e) => {
  if (
    !dom.exportMenu.classList.contains('hidden') &&
    !dom.exportMenu.contains(e.target) &&
    !dom.exportMenuBtn.contains(e.target)
  ) {
    setExportMenuOpen(false);
  }
});

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !dom.exportMenu.classList.contains('hidden')) {
    setExportMenuOpen(false);
  }
});

dom.exportCardBtn.addEventListener('click', () => {
  setExportMenuOpen(false);
  exportShareCardPng(state, showToast);
});

dom.exportPdfBtn.addEventListener('click', () => {
  setExportMenuOpen(false);
  exportReportPdf(state, showToast);
});

dom.exportXlsxBtn.addEventListener('click', () => {
  setExportMenuOpen(false);
  exportSessionExcel(state, showToast);
});
dom.saveSessionBtn.addEventListener('click', saveSessionJson);
dom.loadSessionBtn.addEventListener('click', () => dom.loadSessionInput.click());
dom.loadSessionInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) loadSessionJson(file);
  e.target.value = '';
});

document.querySelectorAll('[data-tf]').forEach((btn) => {
  btn.addEventListener('click', () => setTimelineTimeframe(btn.dataset.tf));
});

dom.timelinePrevBtn.addEventListener('click', () => panTimeline(-1));
dom.timelineNextBtn.addEventListener('click', () => panTimeline(1));
dom.timelineLiveBtn.addEventListener('click', () => {
  state.timelineLive = true;
  state.timelineEndIdx = Math.max(0, state.history.length - 1);
  if (dom.timelineScrubber) dom.timelineScrubber.value = '1000';
  renderTimelineWindow();
});
dom.timelineScrubber.addEventListener('input', (e) => {
  if (state.history.length === 0) return;
  const frac = Number(e.target.value) / 1000;
  const idx = Math.round(frac * (state.history.length - 1));
  state.timelineEndIdx = idx;
  state.timelineLive = frac >= 0.995;
  renderTimelineWindow();
});

window.addEventListener('resize', () => {
  if (state.source !== 'idle') syncCanvasSize();
});

// Boot
window.addEventListener('DOMContentLoaded', () => {
  initChart();
  updateViewBadges();
  syncLockBaselineButton();
  syncCameraFacingFromTrack();
  if (state.depthEnabled) {
    initDepthWorker();
  }
  if ('serviceWorker' in navigator) {
    // Scope follows this directory, so /, /dev/, and /pr-<n>/ each get their own worker.
    navigator.serviceWorker.register('./sw.js', { scope: './' }).catch(() => {});
  }
  window.appReady = true;
  window.__aligned = {
    state,
    extractFrontFeatures,
    evaluatePosture,
    renderStage,
    generateDemoFrame,
    uprightRank,
    detectHeadTurn,
    ingestDepthGap,
    currentDepthGap,
    computeHeadOutline,
    shoulderTrackingQuality,
  };
});
