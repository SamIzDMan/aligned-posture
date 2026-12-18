/* app.js — Aligned: Auto-Adaptive Posture & Breathing Monitor with Personalized Decision Model & Local Depth */

const MEDIAPIPE_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/vision_bundle.mjs';
const MEDIAPIPE_WASM =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

const RING_CIRCUMFERENCE = 2 * Math.PI * 50; // 314.16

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

  // Optional local Depth Anything V2 Web Worker
  depthEnabled: false,
  depthWorker: null,
  depthReady: false,
  depthBusy: false,
  lastDepthAt: 0,
  latestDepthGap: null, // positive = face closer than shoulders

  // 2-step calibration & personalized lightweight decision model
  calibPhase: 0, // 0 = idle, 1 = upright, 2 = forward-head (optional)
  calibSamples: [],
  calibUprightTemp: null,
  baseline: {
    front: null,
    side: null,
  },
  decisionModel: {
    front: null, // { uprightVec, forwardVec, normSq }
    side: null,
  },

  // Continuous background auto-recalibration
  autoAdapt: true,
  lastAnchor: null, // { shMidX, shMidY, shoulderWidth }
  shiftSteadySec: 0,
  shiftSamples: [],
  uprightEnvelopeSec: 0,
  lastAdaptedAt: 0,

  // Live metrics (EMA-smoothed)
  liveScore: null,
  postureState: 'idle',
  primaryIssue: '',
  signals: [
    { name: 'Forward Head', pct: 0, label: '--' },
    { name: 'Head Elevation', pct: 0, label: '--' },
    { name: 'Shoulder Level', pct: 0, label: '--' },
  ],

  // Alerting
  alerts: {
    audio: true,
    notif: false,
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
};

// DOM References
const $ = (id) => document.getElementById(id);
const dom = {
  modeAutoBtn: $('mode-auto-btn'),
  autoModeLabel: $('auto-mode-label'),
  modeFrontBtn: $('mode-front-btn'),
  modeSideBtn: $('mode-side-btn'),
  themeToggleBtn: $('theme-toggle-btn'),
  themeIcon: $('theme-icon'),
  monitorCard: $('monitor-card'),
  stageModeTitle: $('stage-mode-title'),
  detectedViewBadge: $('detected-view-badge'),
  privacyBlurBtn: $('privacy-blur-btn'),
  resetSessionBtn: $('reset-session-btn'),
  video: $('camera-video'),
  canvas: $('stage-canvas'),
  stageEmpty: $('stage-empty'),
  startCameraBtn: $('start-camera-btn'),
  startDemoBtn: $('start-demo-btn'),
  calibrateBtn: $('calibrate-btn'),
  pauseBtn: $('pause-btn'),
  stopBtn: $('stop-btn'),
  calibOverlay: $('calib-overlay'),
  calibStepTitle: $('calib-step-title'),
  calibStepDesc: $('calib-step-desc'),
  calibBarFill: $('calib-bar-fill'),
  calibSkipBtn: $('calib-skip-btn'),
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
        state.latestDepthGap = msg.depthGap;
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
  // Run once every 1.4 seconds off the main thread
  if (nowMs - state.lastDepthAt < 1400) return;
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
  const label = formatClock(new Date());
  state.timelineLabels.push(label);
  state.timelineScores.push(Math.round(score));
  if (state.timelineLabels.length > 60) {
    state.timelineLabels.shift();
    state.timelineScores.shift();
  }
  if (timelineChart) {
    timelineChart.data.labels = state.timelineLabels;
    timelineChart.data.datasets[0].data = state.timelineScores;
    timelineChart.update('none');
  }
}

// --- Automatic Camera Orientation Classifier (Front vs Side) ---
function classifyCameraView(lm, worldLm) {
  const nose = lm[0];
  const lEar = lm[7];
  const rEar = lm[8];
  const lSh = lm[11];
  const rSh = lm[12];
  if (!nose || !lSh || !rSh) return { view: state.activeView, sideProb: 0, facing: 'Front' };

  const shSpanX = Math.abs(rSh.x - lSh.x);
  const shMidY = (lSh.y + rSh.y) / 2;
  const neckHeight = Math.max(0.08, Math.abs(shMidY - nose.y));
  const widthToNeck = shSpanX / neckHeight;

  const cueWidth = clamp((1.02 - widthToNeck) / 0.52, 0, 1);

  const lEarVis = lEar?.visibility ?? 0.5;
  const rEarVis = rEar?.visibility ?? 0.5;
  const earVisAsym = Math.abs(lEarVis - rEarVis);
  const earSpanX = lEar && rEar ? Math.abs(rEar.x - lEar.x) : 0.05;
  const earMidX = lEar && rEar ? (lEar.x + rEar.x) / 2 : nose.x;
  const noseOffsetRatio = Math.abs(nose.x - earMidX) / Math.max(0.03, earSpanX);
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
    if (state.pendingFrames >= 12) {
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
  state.shiftSteadySec = 0;

  dom.video.classList.toggle('no-mirror', view === 'side');
  updateViewBadges();

  if (announce && state.source !== 'idle') {
    showToast(`Camera position adapted: ${facingLabel}`);
  }
}

function updateViewBadges() {
  const isAuto = state.modePreference === 'auto';
  const viewText = state.activeView === 'front' ? 'Front' : state.facingLabel;

  dom.autoModeLabel.textContent =
    isAuto && state.source !== 'idle' ? `Auto (${state.activeView === 'front' ? 'Front' : 'Side'})` : 'Auto';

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

  dom.hudCalibChip.textContent = hasModel
    ? `2-Pose Trained (${state.activeView})`
    : state.baseline[state.activeView]
    ? `Calibrated (${state.activeView})`
    : state.source === 'demo'
    ? 'Demo baseline'
    : 'Auto-adapting';
}

// --- Feature Extraction ---
function extractFrontFeatures(lm, worldLm) {
  const nose = lm[0];
  const lEar = lm[7];
  const rEar = lm[8];
  const lSh = lm[11];
  const rSh = lm[12];
  if (!nose || !lSh || !rSh) return null;

  const shMidX = (lSh.x + rSh.x) / 2;
  const shMidY = (lSh.y + rSh.y) / 2;
  const shoulderWidth = Math.max(0.08, Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y));

  const noseElev = (shMidY - nose.y) / shoulderWidth;
  const earSpan = lEar && rEar ? Math.hypot(rEar.x - lEar.x, rEar.y - lEar.y) : shoulderWidth * 0.41;
  const headToShoulderRatio = earSpan / shoulderWidth;

  let forwardDepthCm = null;
  if (worldLm && worldLm[0] && worldLm[11] && worldLm[12]) {
    const shMidZ = (worldLm[11].z + worldLm[12].z) / 2;
    forwardDepthCm = (shMidZ - worldLm[0].z) * 100;
  }

  const shDx = Math.abs(rSh.x - lSh.x);
  const shDy = Math.abs(rSh.y - lSh.y);
  const shoulderTiltDeg = (Math.atan2(shDy, Math.max(0.01, shDx)) * 180) / Math.PI;

  return {
    shMidX,
    shMidY,
    noseElev,
    shoulderWidth,
    headToShoulderRatio,
    forwardDepthCm,
    localDepthGap: state.depthReady ? state.latestDepthGap : null,
    shoulderTiltDeg,
  };
}

function extractSideFeatures(lm) {
  const leftVis = (lm[7]?.visibility ?? 0.5) + (lm[11]?.visibility ?? 0.5);
  const rightVis = (lm[8]?.visibility ?? 0.5) + (lm[12]?.visibility ?? 0.5);
  const useLeft = leftVis > rightVis;

  const nose = lm[0];
  const ear = useLeft ? lm[7] : lm[8];
  const sh = useLeft ? lm[11] : lm[12];
  const hip = useLeft ? lm[23] : lm[24];
  if (!ear || !sh) return null;

  const facingDir = nose && Math.abs(nose.x - ear.x) > 0.008 ? (nose.x >= ear.x ? 1 : -1) : 1;
  const signedForwardDx = (ear.x - sh.x) * facingDir;
  const dy = Math.max(0.02, sh.y - ear.y);
  const signedForwardHeadDeg = (Math.atan2(signedForwardDx, dy) * 180) / Math.PI;

  let signedTorsoDeg = 0;
  const hipVisible = hip && (hip.visibility ?? 0.6) > 0.45 && hip.y > sh.y + 0.08;
  if (hipVisible) {
    const tDx = (sh.x - hip.x) * facingDir;
    const tDy = Math.max(0.05, hip.y - sh.y);
    signedTorsoDeg = (Math.atan2(tDx, tDy) * 180) / Math.PI;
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
    -f.noseElev * 5, // negative so dropping head increases vector along forward-slouch axis
    (f.localDepthGap ?? 0) * 12,
  ];
}

function toSideVec(s) {
  return [s.signedForwardHeadDeg / 15, s.signedTorsoDeg / 15, s.shoulderY * 5];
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

// --- Continuous Background Auto-Recalibration ---
function runAutoRecalibration(feat, currentScore) {
  if (!state.autoAdapt || state.calibPhase !== 0 || state.source === 'idle') return;

  const anchor = {
    shMidX: feat.shMidX,
    shMidY: feat.shMidY,
    shoulderWidth: feat.shoulderWidth,
  };

  if (!state.lastAnchor) {
    state.lastAnchor = anchor;
    return;
  }

  const posMove = Math.hypot(anchor.shMidX - state.lastAnchor.shMidX, anchor.shMidY - state.lastAnchor.shMidY);
  const scaleMove = Math.abs(anchor.shoulderWidth - state.lastAnchor.shoulderWidth) / Math.max(0.08, state.lastAnchor.shoulderWidth);

  // 1) Detect a significant seating/laptop reposition (chair scoot, desk move, lid tilt)
  const shifted = posMove > 0.11 || scaleMove > 0.16;
  const shouldersLevel = state.activeView === 'front' ? feat.shoulderTiltDeg < 7 : true;

  if (shifted && shouldersLevel) {
    state.shiftSamples.push(feat);
    if (state.shiftSamples.length >= 28) {
      // User has stabilized in a new chair/laptop position for ~1.5-2s -> smoothly adopt new anchor
      const avg = (key) => {
        const vals = state.shiftSamples.map((s) => s[key]).filter((v) => v !== null && v !== undefined);
        return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
      };

      if (state.activeView === 'front') {
        const prev = state.baseline.front || {};
        state.baseline.front = {
          noseElev: Math.max(avg('noseElev') ?? 0.72, (prev.noseElev ?? 0.72) * 0.92),
          shoulderWidth: avg('shoulderWidth') ?? 0.34,
          headToShoulderRatio: prev.headToShoulderRatio ?? avg('headToShoulderRatio') ?? 0.41,
          forwardDepthCm: prev.forwardDepthCm ?? avg('forwardDepthCm') ?? 14.0,
          localDepthGap: avg('localDepthGap') ?? prev.localDepthGap ?? null,
          shoulderTiltDeg: Math.min(4.0, avg('shoulderTiltDeg') ?? 2.0),
        };
      } else {
        state.baseline.side = {
          signedForwardHeadDeg: Math.min(10, avg('signedForwardHeadDeg') ?? 7),
          signedTorsoDeg: Math.min(8, avg('signedTorsoDeg') ?? 4),
          shoulderY: avg('shoulderY') ?? 0.48,
        };
      }

      state.lastAnchor = anchor;
      state.shiftSamples = [];
      state.lastAdaptedAt = performance.now();
      dom.hudCalibChip.textContent = `Auto-adapted (${state.activeView})`;
      showToast('Position shift detected — baseline updated automatically');
    }
  } else {
    state.shiftSamples = [];
  }

  // 2) Slow rolling upright-envelope update (only blends when sitting tall, never learns a slouch)
  if (currentScore >= 86 && shouldersLevel) {
    state.uprightEnvelopeSec += 1 / 30;
    if (state.uprightEnvelopeSec >= 15) {
      state.uprightEnvelopeSec = 0;
      const alpha = 0.08;
      if (state.activeView === 'front' && state.baseline.front) {
        const b = state.baseline.front;
        b.shoulderWidth = b.shoulderWidth * (1 - alpha) + feat.shoulderWidth * alpha;
        // Only adapt noseElev upward or very gently so slouching never lowers the bar
        if (feat.noseElev >= b.noseElev * 0.96) {
          b.noseElev = b.noseElev * (1 - alpha) + feat.noseElev * alpha;
        }
        if (feat.localDepthGap !== null && b.localDepthGap !== null) {
          b.localDepthGap = b.localDepthGap * (1 - alpha) + feat.localDepthGap * alpha;
        }
      }
      state.lastAnchor = anchor;
    }
  }
}

// --- Harsher, Directional Posture Evaluation ---
function evaluatePosture(lm, worldLm) {
  const sensMult = state.alerts.sensitivity === 1 ? 0.82 : state.alerts.sensitivity === 3 ? 1.3 : 1.05;

  if (state.activeView === 'front') {
    const f = extractFrontFeatures(lm, worldLm);
    if (!f) return null;

    if (state.calibPhase > 0) {
      state.calibSamples.push(f);
      return null;
    }

    const base = state.baseline.front || {
      noseElev: 0.72,
      shoulderWidth: 0.34,
      headToShoulderRatio: 0.41,
      forwardDepthCm: 14.0,
      localDepthGap: null,
      shoulderTiltDeg: 2.0,
    };

    // 1. HARSH DIRECTIONAL Forward Head (leaning back = 0 penalty; forward = steep nonlinear penalty)
    const forwardRatioExcess = Math.max(
      0,
      (f.headToShoulderRatio - base.headToShoulderRatio) / Math.max(0.2, base.headToShoulderRatio)
    );
    const scaleCreep = Math.max(0, (f.shoulderWidth - base.shoulderWidth) / Math.max(0.1, base.shoulderWidth));

    let forwardPenalty = 0;
    let forwardLabel = 'Stacked';
    let isReclined = false;

    if (f.forwardDepthCm !== null && base.forwardDepthCm !== null) {
      const forwardExcessCm = f.forwardDepthCm - base.forwardDepthCm;
      if (forwardExcessCm > 0.8) {
        const eff = forwardExcessCm - 0.6;
        // Steep linear + quadratic curve so forward head is graded strictly
        forwardPenalty = clamp((eff * 10.5 + eff * eff * 0.9) * sensMult, 0, 76);
        forwardLabel = `+${forwardExcessCm.toFixed(1)} cm forward`;
      } else if (forwardExcessCm < -1.5) {
        forwardPenalty = 0;
        isReclined = true;
        forwardLabel = 'Reclined / Back';
      }
      // Also reinforce with 2D head-to-shoulder growth
      if (forwardRatioExcess > 0.025) {
        forwardPenalty = clamp(forwardPenalty + (forwardRatioExcess - 0.02) * 140 * sensMult, 0, 78);
      }
    } else {
      const combined = forwardRatioExcess * 0.85 + scaleCreep * 0.5;
      if (combined > 0.028) {
        const eff = combined - 0.022;
        forwardPenalty = clamp((eff * 280 + eff * eff * 900) * sensMult, 0, 76);
        forwardLabel = `+${Math.round(combined * 100)}% forward`;
      } else if (f.headToShoulderRatio < base.headToShoulderRatio * 0.95) {
        forwardPenalty = 0;
        isReclined = true;
        forwardLabel = 'Reclined / Back';
      }
    }

    // Fuse local Depth Anything V2 face-vs-shoulder gap when active
    if (f.localDepthGap !== null) {
      const baseGap = base.localDepthGap ?? 0.08;
      const gapExcess = f.localDepthGap - baseGap;
      if (gapExcess > 0.03) {
        const depthPen = clamp(gapExcess * 240 * sensMult, 0, 72);
        forwardPenalty = Math.max(forwardPenalty, forwardPenalty * 0.5 + depthPen * 0.65);
        forwardLabel = `Depth +${Math.round(gapExcess * 100)}% fwd`;
      } else if (gapExcess < -0.03) {
        isReclined = true;
        forwardPenalty = Math.min(forwardPenalty, 4);
        forwardLabel = 'Depth: Back (OK)';
      }
    }

    // Fuse Personalized 2-Pose Decision Model if trained
    const modelProj = scorePersonalizedModel('front', f);
    if (modelProj !== null) {
      if (modelProj <= -0.15) {
        forwardPenalty = 0;
        isReclined = true;
        forwardLabel = 'Model: Back (OK)';
      } else if (modelProj > 0.25) {
        const modelPen = clamp((modelProj - 0.15) * 78 * sensMult, 0, 80);
        forwardPenalty = Math.max(forwardPenalty, modelPen);
      }
    }

    const forwardScore = clamp(100 - forwardPenalty * 1.35, 5, 100);

    // 2. Head Drop / Neck Flexion
    const elevDrop = Math.max(0, (base.noseElev - f.noseElev) / Math.max(0.2, base.noseElev));
    const headDropPenalty = elevDrop > 0.04 ? clamp((elevDrop - 0.03) * 165 * sensMult, 0, 46) : 0;
    const headScore = clamp(100 - headDropPenalty * 1.9, 8, 100);

    // 3. Shoulder Tilt
    const tiltDelta = Math.max(0, f.shoulderTiltDeg - Math.max(3, base.shoulderTiltDeg));
    const tiltPenalty = clamp(tiltDelta * 2.8 * sensMult, 0, 22);
    const tiltScore = clamp(100 - tiltPenalty * 3.4, 15, 100);

    const score = clamp(100 - (forwardPenalty + headDropPenalty + tiltPenalty), 4, 100);

    runAutoRecalibration(f, score);

    let issue = 'Aligned';
    let cue = isReclined
      ? 'Relaxed & back — no forward-head strain detected.'
      : 'Posture aligned — head stacked over shoulders, airway open.';

    if (score < 80) {
      if (forwardPenalty >= headDropPenalty && forwardPenalty >= tiltPenalty) {
        issue = 'Head too far forward';
        cue = 'Gently glide your chin and head back over your shoulders.';
      } else if (headDropPenalty >= tiltPenalty) {
        issue = 'Head drop / neck slouch';
        cue = 'Lift your chin slightly and lengthen the back of your neck.';
      } else {
        issue = 'Uneven shoulders';
        cue = 'Drop and level both shoulders to relieve upper-back tension.';
      }
    }

    return {
      score,
      issue,
      cue,
      isForwardHead: forwardPenalty >= 15,
      signals: [
        { name: 'Forward Head', pct: forwardScore, label: forwardLabel },
        {
          name: 'Head Elevation',
          pct: headScore,
          label: elevDrop < 0.05 ? 'Upright' : `-${Math.round(elevDrop * 100)}% drop`,
        },
        {
          name: 'Shoulder Level',
          pct: tiltScore,
          label: `${f.shoulderTiltDeg.toFixed(1)}° tilt`,
        },
      ],
    };
  } else {
    const s = extractSideFeatures(lm);
    if (!s) return null;

    if (state.calibPhase > 0) {
      state.calibSamples.push(s);
      return null;
    }

    const base = state.baseline.side || {
      signedForwardHeadDeg: 7,
      signedTorsoDeg: 4,
      shoulderY: 0.48,
    };

    // 1. HARSH DIRECTIONAL Forward Head (positive = forward -> steep curve; negative = back -> 0 penalty)
    const fhForwardExcess = s.signedForwardHeadDeg - base.signedForwardHeadDeg;
    let fhPenalty = 0;
    if (fhForwardExcess > 2) {
      const eff = fhForwardExcess - 1.5;
      fhPenalty = clamp((eff * 3.8 + eff * eff * 0.08) * sensMult, 0, 76);
    }

    const modelProj = scorePersonalizedModel('side', s);
    if (modelProj !== null && modelProj > 0.25) {
      fhPenalty = Math.max(fhPenalty, clamp((modelProj - 0.15) * 78 * sensMult, 0, 80));
    }

    const fhScore = clamp(100 - fhPenalty * 1.32, 5, 100);
    const fhLabel =
      s.signedForwardHeadDeg <= base.signedForwardHeadDeg - 3
        ? `${Math.abs(Math.round(s.signedForwardHeadDeg))}° back (OK)`
        : fhForwardExcess <= 2.5
        ? 'Stacked'
        : `+${Math.round(s.signedForwardHeadDeg)}° forward`;

    // 2. Forward Upper-Back Rounding
    const torsoForwardExcess = s.hipVisible
      ? Math.max(0, s.signedTorsoDeg - base.signedTorsoDeg)
      : Math.max(0, (s.shoulderY - base.shoulderY) * 120);
    const torsoPenalty = torsoForwardExcess > 3.5 ? clamp((torsoForwardExcess - 2.5) * 2.4 * sensMult, 0, 40) : 0;
    const torsoScore = clamp(100 - torsoPenalty * 2.1, 10, 100);
    const torsoLabel = s.hipVisible
      ? s.signedTorsoDeg < -3
        ? 'Reclined (OK)'
        : torsoForwardExcess <= 4
        ? 'Stacked'
        : `+${Math.round(s.signedTorsoDeg)}° hunched`
      : torsoForwardExcess <= 4
      ? 'Stacked'
      : 'Slumped';

    // 3. Airway & Diaphragm Opening
    const airwayScore = clamp(100 - (fhPenalty * 0.95 + torsoPenalty * 1.1), 8, 100);
    const score = clamp(100 - (fhPenalty + torsoPenalty), 4, 100);

    runAutoRecalibration(s, score);

    let issue = 'Aligned';
    let cue =
      s.signedForwardHeadDeg <= base.signedForwardHeadDeg - 3
        ? 'Head resting back — zero forward-head strain, airway open.'
        : 'Side profile aligned — ears stacked over shoulders, ribs open.';

    if (score < 80) {
      if (fhPenalty >= torsoPenalty) {
        issue = 'Head too far forward';
        cue = 'Gently draw your chin back so your ear stacks over your shoulder.';
      } else {
        issue = 'Upper-back rounding';
        cue = 'Lift your sternum and unround your upper back for fuller breaths.';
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
          name: 'Airway & Rib Opening',
          pct: airwayScore,
          label: airwayScore >= 78 ? 'Open' : airwayScore >= 52 ? 'Restricted' : 'Compressed',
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
    const shY = 0.58 + breath;
    const tilt = posFwd * 0.016;
    const headDrop = posFwd * 0.065 - backAmt * 0.01;

    lm[0] = { x: 0.5, y: 0.33 + headDrop + breath, z: -0.14 - posFwd * 0.09, visibility: 0.98 };
    lm[7] = { x: 0.5 - earHalf, y: 0.32 + headDrop, z: -0.04, visibility: 0.96 };
    lm[8] = { x: 0.5 + earHalf, y: 0.32 + headDrop, z: -0.04, visibility: 0.96 };
    lm[11] = { x: 0.5 - shW / 2, y: shY - tilt, z: 0, visibility: 0.98 };
    lm[12] = { x: 0.5 + shW / 2, y: shY + tilt, z: 0, visibility: 0.98 };
    lm[23] = { x: 0.39, y: 0.88, z: 0, visibility: 0.65 };
    lm[24] = { x: 0.61, y: 0.88, z: 0, visibility: 0.65 };

    worldLm[11] = { x: -0.18, y: 0.0, z: 0.0, visibility: 0.98 };
    worldLm[12] = { x: 0.18, y: 0.0, z: 0.0, visibility: 0.98 };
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

  if (state.source === 'camera' && !state.skeletonOnly && dom.video.readyState >= 2) {
    ctx.save();
    if (state.activeView === 'front') {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(dom.video, 0, 0, w, h);
    ctx.restore();
    ctx.fillStyle = 'rgba(14, 19, 17, 0.18)';
    ctx.fillRect(0, 0, w, h);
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
    const mirror = state.source === 'camera' && state.activeView === 'front';
    return {
      x: (mirror ? 1 - pt.x : pt.x) * w,
      y: pt.y * h,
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
    const lEar = toPx(lm[7]);
    const rEar = toPx(lm[8]);
    const lSh = toPx(lm[11]);
    const rSh = toPx(lm[12]);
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
    ctx.moveTo(lEar.x, lEar.y);
    ctx.lineTo(nose.x, nose.y);
    ctx.lineTo(rEar.x, rEar.y);
    ctx.stroke();

    if (state.source === 'demo' || state.skeletonOnly) {
      ctx.strokeStyle = evalResult?.isForwardHead
        ? 'rgba(224, 106, 90, 0.65)'
        : 'rgba(255,255,255,0.22)';
      ctx.lineWidth = evalResult?.isForwardHead ? 2.5 : 2;
      const rx = Math.max(26, Math.abs(rEar.x - lEar.x) * 0.55);
      ctx.beginPath();
      ctx.ellipse(nose.x, nose.y - 4, rx, rx * 1.22, 0, 0, Math.PI * 2);
      ctx.stroke();
    }

    [lSh, rSh, lEar, rEar, nose].forEach((pt) => {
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

// --- UI Sync ---
function updateMetricsUI(evalResult) {
  if (!evalResult) return;

  state.liveScore =
    state.liveScore === null
      ? evalResult.score
      : state.liveScore * 0.74 + evalResult.score * 0.26;

  const rounded = Math.round(state.liveScore);
  const pState = rounded >= 80 ? 'aligned' : rounded >= 55 ? 'drift' : 'slouch';
  state.postureState = pState;
  state.primaryIssue = evalResult.issue;
  state.signals = evalResult.signals;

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
  if (pState !== 'aligned') dom.stageCueBanner.classList.add(pState);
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

  dom.kpiStateBadge.className = `status-badge ${pState}`;
  dom.kpiStateBadge.textContent =
    pState === 'aligned' ? 'Aligned' : pState === 'drift' ? 'Drifting' : 'Slouching';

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
    dom.kpiBreathingSub.textContent = 'Unrestricted diaphragm';
  } else if (rounded >= 55) {
    dom.kpiBreathingStatus.textContent = 'Mild';
    dom.kpiBreathingSub.textContent = 'Slight chest narrowing';
  } else {
    dom.kpiBreathingStatus.textContent = 'Tight';
    dom.kpiBreathingSub.textContent = 'Compressed ribcage';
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
  if (state.liveScore === null || state.calibPhase > 0) return;

  state.activeSeconds += 1;
  state.scoreSum += state.liveScore;
  state.scoreCount += 1;
  if (state.liveScore >= 75) state.alignedSeconds += 1;

  pushTimelinePoint(state.liveScore);

  if (state.postureState === 'slouch') {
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

// --- 2-Step Guided Calibration (Trains Personalized Decision Classifier) ---
function averageSamples(samples, view) {
  const avg = (key) => {
    const valid = samples.map((s) => s[key]).filter((v) => v !== null && v !== undefined);
    return valid.length ? valid.reduce((sum, v) => sum + v, 0) / valid.length : null;
  };
  if (view === 'front') {
    return {
      noseElev: avg('noseElev'),
      shoulderWidth: avg('shoulderWidth'),
      headToShoulderRatio: avg('headToShoulderRatio'),
      forwardDepthCm: avg('forwardDepthCm'),
      localDepthGap: avg('localDepthGap'),
      shoulderTiltDeg: avg('shoulderTiltDeg'),
    };
  }
  return {
    signedForwardHeadDeg: avg('signedForwardHeadDeg'),
    signedTorsoDeg: avg('signedTorsoDeg'),
    shoulderY: avg('shoulderY'),
  };
}

function startCalibration() {
  if (state.source === 'idle') return;
  state.calibPhase = 1;
  state.calibSamples = [];
  state.calibUprightTemp = null;
  dom.calibStepTitle.textContent = 'Step 1 of 2: Sit tall & hold steady';
  dom.calibStepDesc.textContent = 'Locking your personal upright baseline...';
  dom.calibSkipBtn.classList.add('hidden');
  dom.calibBarFill.style.width = '0%';
  dom.calibOverlay.classList.remove('hidden');
}

function advanceCalibrationPhase() {
  const view = state.activeView;
  if (state.calibPhase === 1) {
    const upright = averageSamples(state.calibSamples, view);
    state.baseline[view] = upright;
    state.calibUprightTemp = upright;

    // Move to Step 2: optional forward-head sample to train personalized classifier
    state.calibPhase = 2;
    state.calibSamples = [];
    dom.calibStepTitle.textContent = 'Step 2 of 2: Jut your head forward slightly';
    dom.calibStepDesc.textContent = 'Teaches the local decision model what your forward-head slouch looks like...';
    dom.calibSkipBtn.classList.remove('hidden');
    dom.calibBarFill.style.width = '0%';
  } else if (state.calibPhase === 2) {
    const forward = averageSamples(state.calibSamples, view);
    const uVec = view === 'front' ? toFrontVec(state.calibUprightTemp) : toSideVec(state.calibUprightTemp);
    const fVec = view === 'front' ? toFrontVec(forward) : toSideVec(forward);
    let normSq = 0;
    for (let i = 0; i < uVec.length; i++) {
      const d = fVec[i] - uVec[i];
      normSq += d * d;
    }
    if (normSq > 0.04) {
      state.decisionModel[view] = { uprightVec: uVec, forwardVec: fVec, normSq };
      showToast(`Personalized 2-pose decision model trained (${view})`);
    } else {
      showToast(`Upright baseline saved (${view})`);
    }
    state.calibPhase = 0;
    dom.calibOverlay.classList.add('hidden');
    updateViewBadges();
  }
}

function skipCalibrationStep2() {
  if (state.calibPhase === 2) {
    state.calibPhase = 0;
    dom.calibOverlay.classList.add('hidden');
    updateViewBadges();
    showToast(`Upright baseline locked for ${state.activeView} view`);
  }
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
      if (result?.landmarks?.length > 0) {
        landmarks = result.landmarks[0];
        worldLandmarks = result.worldLandmarks?.[0] || null;
      }
    } else {
      return;
    }
  }

  if (landmarks) {
    updateActiveViewFromClassifier(landmarks, worldLandmarks);
    maybeRunDepthEstimate(nowMs, landmarks);

    const evalRes = evaluatePosture(landmarks, worldLandmarks);
    if (state.calibPhase > 0) {
      const targetFrames = state.calibPhase === 1 ? 22 : 26;
      const pct = Math.min(100, (state.calibSamples.length / targetFrames) * 100);
      dom.calibBarFill.style.width = `${pct}%`;
      if (state.calibSamples.length >= targetFrames) {
        advanceCalibrationPhase();
      }
    } else if (evalRes) {
      updateMetricsUI(evalRes);
    }
    renderStage(landmarks, evalRes);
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
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    } catch {
      state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses: 1,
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
function syncCanvasSize() {
  const rect = dom.canvas.parentElement.getBoundingClientRect();
  dom.canvas.width = Math.max(640, Math.round(rect.width));
  dom.canvas.height = Math.max(400, Math.round(rect.height));
}

function setControlsActive(active) {
  dom.calibrateBtn.disabled = !active;
  dom.pauseBtn.disabled = !active;
  dom.stopBtn.disabled = !active;
  dom.stageEmpty.classList.toggle('hidden', active);
}

async function startCamera() {
  stopTracking();
  dom.startCameraBtn.disabled = true;
  dom.startCameraBtn.textContent = 'Starting...';

  try {
    await ensurePoseLandmarker();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 960 },
        height: { ideal: 600 },
      },
      audio: false,
    });

    state.stream = stream;
    dom.video.srcObject = stream;
    await dom.video.play();

    syncCanvasSize();
    state.source = 'camera';
    state.paused = false;
    state.lastSampleTime = performance.now();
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
  state.source = 'idle';
  state.paused = false;
  state.calibPhase = 0;
  dom.calibOverlay.classList.add('hidden');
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
  state.liveScore = null;

  if (timelineChart) {
    timelineChart.data.labels = [];
    timelineChart.data.datasets[0].data = [];
    timelineChart.update('none');
  }

  dom.kpiAvgScore.textContent = '--';
  dom.kpiAlignedPct.textContent = '--';
  dom.kpiAlignedTime.textContent = '0m 00s active';
  dom.kpiAlertCount.textContent = '0';
  dom.kpiRecoverySub.textContent = 'No episodes yet';
  dom.kpiBreathingStatus.textContent = '--';
  dom.kpiBreathingSub.textContent = 'Airway & diaphragm';
  dom.kpiStateBadge.className = 'status-badge idle';
  dom.kpiStateBadge.textContent = state.source === 'idle' ? 'Idle' : 'Tracking';
  renderEpisodeLog();
  showToast('Session analytics reset');
}

function setModePreference(pref) {
  state.modePreference = pref;
  dom.modeAutoBtn.setAttribute('aria-pressed', String(pref === 'auto'));
  dom.modeFrontBtn.setAttribute('aria-pressed', String(pref === 'front'));
  dom.modeSideBtn.setAttribute('aria-pressed', String(pref === 'side'));

  if (pref === 'front' || pref === 'side') {
    applyResolvedView(pref, pref === 'front' ? 'Front' : 'Side', false);
  } else {
    updateViewBadges();
    showToast('Auto angle detection enabled');
  }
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
dom.modeAutoBtn.addEventListener('click', () => setModePreference('auto'));
dom.modeFrontBtn.addEventListener('click', () => setModePreference('front'));
dom.modeSideBtn.addEventListener('click', () => setModePreference('side'));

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

dom.privacyBlurBtn.addEventListener('click', () => {
  state.skeletonOnly = !state.skeletonOnly;
  dom.privacyBlurBtn.setAttribute('aria-pressed', String(state.skeletonOnly));
  showToast(state.skeletonOnly ? 'Skeleton-only privacy view enabled' : 'Video preview enabled');
});

dom.resetSessionBtn.addEventListener('click', resetSession);
dom.startCameraBtn.addEventListener('click', startCamera);
dom.startDemoBtn.addEventListener('click', startDemo);
dom.calibrateBtn.addEventListener('click', startCalibration);
dom.calibSkipBtn.addEventListener('click', skipCalibrationStep2);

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
  showToast(state.autoAdapt ? 'Continuous auto-recalibration enabled' : 'Baseline locked to manual calibration');
});

dom.toggleDepth.addEventListener('change', (e) => {
  state.depthEnabled = e.target.checked;
  if (state.depthEnabled) {
    initDepthWorker();
  } else {
    state.latestDepthGap = null;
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

dom.testAlertBtn.addEventListener('click', () => triggerPostureAlert('Test alert', true));
dom.exportCsvBtn.addEventListener('click', exportCsv);

window.addEventListener('resize', () => {
  if (state.source !== 'idle') syncCanvasSize();
});

// Boot
window.addEventListener('DOMContentLoaded', () => {
  initChart();
  updateViewBadges();
  window.appReady = true;
});
