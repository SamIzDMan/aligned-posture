/* app.js — Aligned: 100% On-Device Posture & Breathing Monitor MVP */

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
  mode: 'front', // 'front' | 'side'
  source: 'idle', // 'idle' | 'camera' | 'demo'
  paused: false,
  skeletonOnly: false,
  demoPreset: 'workday', // 'workday' | 'upright' | 'drift' | 'slouch'
  demoPhase: 0,

  // Pose engine
  poseLandmarker: null,
  modelLoading: false,
  stream: null,
  rafId: null,
  lastVideoTime: -1,
  lastSampleTime: 0,

  // Calibration
  calibrating: false,
  calibSamples: [],
  baseline: {
    front: null,
    side: null,
  },

  // Live metrics (EMA-smoothed)
  liveScore: null,
  postureState: 'idle', // 'idle' | 'aligned' | 'drift' | 'slouch'
  primaryIssue: '',
  signals: [
    { name: 'Head Elevation', pct: 0, label: '--' },
    { name: 'Screen Distance', pct: 0, label: '--' },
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
  modeFrontBtn: $('mode-front-btn'),
  modeSideBtn: $('mode-side-btn'),
  themeToggleBtn: $('theme-toggle-btn'),
  themeIcon: $('theme-icon'),
  monitorCard: $('monitor-card'),
  stageModeTitle: $('stage-mode-title'),
  privacyBlurBtn: $('privacy-blur-btn'),
  resetSessionBtn: $('reset-session-btn'),
  video: $('camera-video'),
  canvas: $('stage-canvas'),
  stageEmpty: $('stage-empty'),
  emptyTitle: $('empty-title'),
  emptyDesc: $('empty-desc'),
  startCameraBtn: $('start-camera-btn'),
  startDemoBtn: $('start-demo-btn'),
  calibrateBtn: $('calibrate-btn'),
  pauseBtn: $('pause-btn'),
  stopBtn: $('stop-btn'),
  calibOverlay: $('calib-overlay'),
  calibBarFill: $('calib-bar-fill'),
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
  }, 2800);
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
    const notes = [523.25, 659.25]; // C5 -> E5 soft warm interval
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
    // Audio blocked before user gesture
  }
}

function triggerPostureAlert(reason, isTest = false) {
  if (!isTest) {
    state.alertCount += 1;
    state.lastAlertAt = performance.now();
  }

  dom.monitorCard.classList.add('alert-pulse');
  setTimeout(() => dom.monitorCard.classList.remove('alert-pulse'), 1800);

  if (state.alerts.audio) {
    playGentleChime();
  }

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
          ? 'Test alert: lift your chin and stack ears over shoulders.'
          : `${reason || 'Slouch detected'} — lengthen spine and open chest.`,
        silent: true,
      });
    } catch {
      // Sandboxed iframe may restrict OS notifications
    }
  }

  if (isTest) {
    showToast('Test alert triggered (visual pulse + enabled cues)');
  }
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

// --- Biomechanical Geometry Extraction ---
function extractFrontFeatures(lm) {
  const nose = lm[0];
  const lEar = lm[7];
  const rEar = lm[8];
  const lSh = lm[11];
  const rSh = lm[12];
  if (!nose || !lSh || !rSh) return null;

  const shMidX = (lSh.x + rSh.x) / 2;
  const shMidY = (lSh.y + rSh.y) / 2;
  const shoulderWidth = Math.max(0.08, Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y));

  // Scale-invariant head elevation above shoulder line
  const noseElev = (shMidY - nose.y) / shoulderWidth;
  const earMidY = lEar && rEar ? (lEar.y + rEar.y) / 2 : nose.y;
  const earElev = (shMidY - earMidY) / shoulderWidth;

  // Shoulder tilt in degrees from horizontal
  const shDx = Math.abs(rSh.x - lSh.x);
  const shDy = Math.abs(rSh.y - lSh.y);
  const shoulderTiltDeg = (Math.atan2(shDy, Math.max(0.01, shDx)) * 180) / Math.PI;

  return {
    noseElev,
    earElev,
    shoulderWidth,
    shoulderTiltDeg,
  };
}

function extractSideFeatures(lm) {
  // Choose whichever side profile is more clearly visible
  const leftVis = (lm[7]?.visibility ?? 0.5) + (lm[11]?.visibility ?? 0.5);
  const rightVis = (lm[8]?.visibility ?? 0.5) + (lm[12]?.visibility ?? 0.5);
  const useLeft = leftVis >= rightVis;

  const ear = useLeft ? lm[7] : lm[8];
  const sh = useLeft ? lm[11] : lm[12];
  const hip = useLeft ? lm[23] : lm[24];
  if (!ear || !sh) return null;

  // Forward head angle from vertical (0° = ear stacked directly above shoulder)
  const dx = Math.abs(ear.x - sh.x);
  const dy = Math.max(0.02, sh.y - ear.y);
  const forwardHeadDeg = (Math.atan2(dx, dy) * 180) / Math.PI;

  // Torso slump angle if hip is in frame
  let torsoAngleDeg = 0;
  const hipVisible = hip && (hip.visibility ?? 0.6) > 0.45 && hip.y > sh.y + 0.08;
  if (hipVisible) {
    const tDx = Math.abs(sh.x - hip.x);
    const tDy = Math.max(0.05, hip.y - sh.y);
    torsoAngleDeg = (Math.atan2(tDx, tDy) * 180) / Math.PI;
  }

  return {
    side: useLeft ? 'left' : 'right',
    forwardHeadDeg,
    torsoAngleDeg,
    shoulderY: sh.y,
    hipVisible,
  };
}

function evaluatePosture(lm) {
  const sensMult = state.alerts.sensitivity === 1 ? 0.78 : state.alerts.sensitivity === 3 ? 1.28 : 1.0;

  if (state.mode === 'front') {
    const f = extractFrontFeatures(lm);
    if (!f) return null;

    if (state.calibrating) {
      state.calibSamples.push(f);
      return null;
    }

    const base = state.baseline.front || {
      noseElev: 0.72,
      earElev: 0.68,
      shoulderWidth: 0.34,
      shoulderTiltDeg: 2.0,
    };

    // 1. Head drop (slouch / looking down)
    const elevDrop = Math.max(0, (base.noseElev - f.noseElev) / Math.max(0.2, base.noseElev));
    const headDropPenalty = clamp(elevDrop * 155 * sensMult, 0, 55);
    const headScore = clamp(100 - headDropPenalty * 1.7, 10, 100);

    // 2. Screen creep (leaning closer enlarges shoulder width)
    const leanRatio = Math.max(0, (f.shoulderWidth - base.shoulderWidth) / Math.max(0.1, base.shoulderWidth));
    const leanPenalty = clamp(leanRatio * 145 * sensMult, 0, 40);
    const distScore = clamp(100 - leanPenalty * 2.1, 10, 100);

    // 3. Shoulder tilt
    const tiltDelta = Math.max(0, f.shoulderTiltDeg - Math.max(3, base.shoulderTiltDeg));
    const tiltPenalty = clamp(tiltDelta * 3.1 * sensMult, 0, 25);
    const tiltScore = clamp(100 - tiltPenalty * 3.2, 15, 100);

    const score = clamp(100 - (headDropPenalty + leanPenalty + tiltPenalty), 5, 100);

    // Determine primary issue & corrective cue
    let issue = 'Aligned';
    let cue = 'Posture aligned — shoulders stacked, airway open.';
    if (score < 80) {
      if (headDropPenalty >= leanPenalty && headDropPenalty >= tiltPenalty) {
        issue = 'Head drop / neck slouch';
        cue = 'Lift your chin slightly and lengthen the back of your neck.';
      } else if (leanPenalty >= tiltPenalty) {
        issue = 'Forward screen lean';
        cue = 'Ease back into your chair and relax shoulders away from screen.';
      } else {
        issue = 'Uneven shoulders';
        cue = 'Drop and level both shoulders to relieve upper-back tension.';
      }
    }

    return {
      score,
      issue,
      cue,
      signals: [
        {
          name: 'Head Elevation',
          pct: headScore,
          label: elevDrop < 0.06 ? 'Upright' : `-${Math.round(elevDrop * 100)}% drop`,
        },
        {
          name: 'Screen Distance',
          pct: distScore,
          label: leanRatio < 0.07 ? 'Balanced' : `+${Math.round(leanRatio * 100)}% closer`,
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

    if (state.calibrating) {
      state.calibSamples.push(s);
      return null;
    }

    const base = state.baseline.side || {
      forwardHeadDeg: 9,
      torsoAngleDeg: 6,
      shoulderY: 0.48,
    };

    // 1. Forward head posture (tech neck)
    const fhDelta = Math.max(0, s.forwardHeadDeg - base.forwardHeadDeg);
    const fhPenalty = clamp(fhDelta * 2.4 * sensMult, 0, 58);
    const fhScore = clamp(100 - fhPenalty * 1.6, 10, 100);

    // 2. Torso slump / rounded upper back
    const torsoDelta = s.hipVisible
      ? Math.max(0, s.torsoAngleDeg - base.torsoAngleDeg)
      : Math.max(0, (s.shoulderY - base.shoulderY) * 120);
    const torsoPenalty = clamp(torsoDelta * 2.0 * sensMult, 0, 42);
    const torsoScore = clamp(100 - torsoPenalty * 2.0, 10, 100);

    // 3. Chest / breathing openness
    const airwayScore = clamp(100 - (fhPenalty * 0.9 + torsoPenalty * 1.15), 10, 100);

    const score = clamp(100 - (fhPenalty + torsoPenalty), 5, 100);

    let issue = 'Aligned';
    let cue = 'Side profile aligned — ears stacked over shoulders, ribs open.';
    if (score < 80) {
      if (fhPenalty >= torsoPenalty) {
        issue = 'Forward head (tech neck)';
        cue = 'Gently glide your chin back so your ear aligns over your shoulder.';
      } else {
        issue = 'Upper-back rounding';
        cue = 'Lift your sternum and unround your upper back for fuller breaths.';
      }
    }

    return {
      score,
      issue,
      cue,
      signals: [
        {
          name: 'Cervical Alignment',
          pct: fhScore,
          label: `${Math.round(s.forwardHeadDeg)}° forward`,
        },
        {
          name: 'Thoracic / Back Stack',
          pct: torsoScore,
          label: s.hipVisible ? `${Math.round(s.torsoAngleDeg)}° curve` : torsoDelta < 4 ? 'Stacked' : 'Slumped',
        },
        {
          name: 'Airway & Rib Opening',
          pct: airwayScore,
          label: airwayScore >= 78 ? 'Open' : airwayScore >= 52 ? 'Restricted' : 'Compressed',
        },
      ],
    };
  }
}

// --- Synthetic Demo Landmarks (33-point MediaPipe format) ---
function generateDemoLandmarks(tSec) {
  let slouchFactor = 0; // 0 = upright, 0.45 = drift, 0.95 = deep slouch
  if (state.demoPreset === 'upright') {
    slouchFactor = 0.05 + Math.sin(tSec * 1.2) * 0.03;
  } else if (state.demoPreset === 'drift') {
    slouchFactor = 0.48 + Math.sin(tSec * 1.1) * 0.05;
  } else if (state.demoPreset === 'slouch') {
    slouchFactor = 0.92 + Math.sin(tSec * 1.4) * 0.04;
  } else {
    // 'workday': smooth realistic cycle between upright -> drift -> slouch -> recovery
    const cycle = (tSec % 24) / 24;
    if (cycle < 0.35) slouchFactor = 0.08;
    else if (cycle < 0.55) slouchFactor = 0.08 + ((cycle - 0.35) / 0.2) * 0.85;
    else if (cycle < 0.82) slouchFactor = 0.93;
    else slouchFactor = 0.93 - ((cycle - 0.82) / 0.18) * 0.85;
  }

  const breath = Math.sin(tSec * 2.1) * 0.004;
  const lm = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.1 }));

  if (state.mode === 'front') {
    const shW = 0.34 + slouchFactor * 0.065; // leans slightly closer to camera
    const shY = 0.58 + breath;
    const tilt = slouchFactor * 0.025;
    const headDrop = slouchFactor * 0.095;

    lm[0] = { x: 0.5, y: 0.33 + headDrop + breath, z: -0.1, visibility: 0.98 }; // nose
    lm[2] = { x: 0.47, y: 0.30 + headDrop, z: -0.09, visibility: 0.95 }; // L eye
    lm[5] = { x: 0.53, y: 0.30 + headDrop, z: -0.09, visibility: 0.95 }; // R eye
    lm[7] = { x: 0.43 - slouchFactor * 0.01, y: 0.32 + headDrop, z: -0.02, visibility: 0.96 }; // L ear
    lm[8] = { x: 0.57 + slouchFactor * 0.01, y: 0.32 + headDrop, z: -0.02, visibility: 0.96 }; // R ear
    lm[11] = { x: 0.5 - shW / 2, y: shY - tilt, z: 0, visibility: 0.98 }; // L shoulder
    lm[12] = { x: 0.5 + shW / 2, y: shY + tilt, z: 0, visibility: 0.98 }; // R shoulder
    lm[13] = { x: 0.5 - shW / 2 - 0.04, y: 0.78, z: 0, visibility: 0.85 }; // L elbow
    lm[14] = { x: 0.5 + shW / 2 + 0.04, y: 0.78, z: 0, visibility: 0.85 }; // R elbow
    lm[23] = { x: 0.39, y: 0.88, z: 0, visibility: 0.6 }; // L hip
    lm[24] = { x: 0.61, y: 0.88, z: 0, visibility: 0.6 }; // R hip
  } else {
    // Side profile (facing right)
    const hipX = 0.43;
    const hipY = 0.84;
    const shX = hipX + 0.02 + slouchFactor * 0.075;
    const shY = 0.51 + slouchFactor * 0.045 + breath;
    const earX = shX + 0.025 + slouchFactor * 0.11;
    const earY = 0.31 + slouchFactor * 0.05 + breath;

    lm[0] = { x: earX + 0.065, y: earY + 0.015, z: 0, visibility: 0.95 }; // nose
    lm[8] = { x: earX, y: earY, z: 0, visibility: 0.98 }; // right ear
    lm[12] = { x: shX, y: shY, z: 0, visibility: 0.98 }; // right shoulder
    lm[14] = { x: shX + 0.04, y: 0.72, z: 0, visibility: 0.9 }; // right elbow
    lm[16] = { x: shX + 0.17, y: 0.71, z: 0, visibility: 0.85 }; // right wrist (typing)
    lm[24] = { x: hipX, y: hipY, z: 0, visibility: 0.92 }; // right hip
  }

  return lm;
}

// --- Canvas Rendering ---
function renderStage(lm, evalResult) {
  const w = dom.canvas.width;
  const h = dom.canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Background
  if (state.source === 'camera' && !state.skeletonOnly && dom.video.readyState >= 2) {
    ctx.save();
    if (state.mode === 'front') {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(dom.video, 0, 0, w, h);
    ctx.restore();
    // Subtle readability vignette
    ctx.fillStyle = 'rgba(14, 19, 17, 0.18)';
    ctx.fillRect(0, 0, w, h);
  } else {
    // Clean ergonomic grid backdrop (for Demo Mode or Skeleton-Only Privacy Mode)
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

    // Draw subtle desk reference in Demo Mode (Side view)
    if (state.source === 'demo' && state.mode === 'side') {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(w * 0.56, h * 0.74);
      ctx.lineTo(w * 0.9, h * 0.74);
      ctx.stroke();
      // Laptop silhouette
      ctx.beginPath();
      ctx.moveTo(w * 0.68, h * 0.74);
      ctx.lineTo(w * 0.78, h * 0.74);
      ctx.lineTo(w * 0.82, h * 0.54);
      ctx.stroke();
    }
  }

  if (!lm) return;

  const score = evalResult?.score ?? 85;
  const strokeColor =
    score >= 80 ? '#4ca893' : score >= 55 ? '#e09a45' : '#e06a5a';

  const toPx = (pt) => {
    const mirror = state.source === 'camera' && state.mode === 'front';
    return {
      x: (mirror ? 1 - pt.x : pt.x) * w,
      y: pt.y * h,
    };
  };

  // Draw ideal plumb-line reference
  if (state.mode === 'side') {
    const rightVis = (lm[8]?.visibility ?? 0) + (lm[12]?.visibility ?? 0);
    const leftVis = (lm[7]?.visibility ?? 0) + (lm[11]?.visibility ?? 0);
    const sh = toPx(leftVis > rightVis ? lm[11] : lm[12]);
    const ear = toPx(leftVis > rightVis ? lm[7] : lm[8]);
    const hip = toPx(leftVis > rightVis ? lm[23] : lm[24]);

    // Ideal vertical alignment guide through shoulder
    ctx.save();
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = 'rgba(76, 168, 147, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(sh.x, sh.y - h * 0.32);
    ctx.lineTo(sh.x, sh.y + h * 0.38);
    ctx.stroke();
    ctx.restore();

    // Spine & cervical line
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 4;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(hip.x, hip.y);
    ctx.lineTo(sh.x, sh.y);
    ctx.lineTo(ear.x, ear.y);
    ctx.stroke();

    // Head circle outline in demo/skeleton mode
    if (state.source === 'demo' || state.skeletonOnly) {
      ctx.strokeStyle = 'rgba(255,255,255,0.22)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ear.x + 12, ear.y - 4, 28, 0, Math.PI * 2);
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

    // Ideal horizontal shoulder line
    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(76, 168, 147, 0.4)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lSh.x - 24, shMid.y);
    ctx.lineTo(rSh.x + 24, shMid.y);
    ctx.stroke();
    ctx.restore();

    // Skeleton connections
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
      ctx.strokeStyle = 'rgba(255,255,255,0.2)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.ellipse(nose.x, nose.y - 4, 34, 42, 0, 0, Math.PI * 2);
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

  // EMA smoothing so numbers feel calm and readable
  state.liveScore =
    state.liveScore === null
      ? evalResult.score
      : state.liveScore * 0.78 + evalResult.score * 0.22;

  const rounded = Math.round(state.liveScore);
  const pState = rounded >= 80 ? 'aligned' : rounded >= 55 ? 'drift' : 'slouch';
  state.postureState = pState;
  state.primaryIssue = evalResult.issue;
  state.signals = evalResult.signals;

  // Ring gauge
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

  // HUD & Cue Banner
  dom.hudDot.className = `hud-dot ${pState}`;
  dom.hudStatusText.textContent =
    state.source === 'demo' ? `Demo • ${rounded}/100` : `Live • ${rounded}/100`;

  dom.stageCueBanner.classList.remove('hidden', 'drift', 'slouch');
  if (pState !== 'aligned') dom.stageCueBanner.classList.add(pState);
  dom.stageCueText.textContent = evalResult.cue;

  if (pState === 'slouch' && state.slouchStreakSec > 0.5) {
    const remaining = Math.max(0, Math.ceil(state.alerts.graceSec - state.slouchStreakSec));
    dom.stageCueTimer.textContent =
      remaining > 0 ? `Alert in ${remaining}s` : 'Alert active';
  } else {
    dom.stageCueTimer.textContent = '';
  }

  // Signal bars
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

  // Top KPI Strip
  dom.kpiStateBadge.className = `status-badge ${pState}`;
  dom.kpiStateBadge.textContent =
    pState === 'aligned' ? 'Aligned' : pState === 'drift' ? 'Drifting' : 'Slouching';

  const avg = state.scoreCount > 0 ? Math.round(state.scoreSum / state.scoreCount) : rounded;
  dom.kpiAvgScore.textContent = String(avg);
  dom.kpiScoreSub.textContent =
    state.baseline[state.mode] ? 'Calibrated baseline' : 'Using default baseline';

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

  // Breathing Space KPI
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
  if (state.liveScore === null || state.calibrating) return;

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

// --- Calibration ---
function startCalibration() {
  if (state.source === 'idle') return;
  state.calibrating = true;
  state.calibSamples = [];
  dom.calibOverlay.classList.remove('hidden');
  dom.calibBarFill.style.width = '0%';
}

function finishCalibration() {
  state.calibrating = false;
  dom.calibOverlay.classList.add('hidden');
  const samples = state.calibSamples;
  if (samples.length === 0) return;

  if (state.mode === 'front') {
    const avg = (key) => samples.reduce((sum, s) => sum + s[key], 0) / samples.length;
    state.baseline.front = {
      noseElev: avg('noseElev'),
      earElev: avg('earElev'),
      shoulderWidth: avg('shoulderWidth'),
      shoulderTiltDeg: avg('shoulderTiltDeg'),
    };
  } else {
    const avg = (key) => samples.reduce((sum, s) => sum + s[key], 0) / samples.length;
    state.baseline.side = {
      forwardHeadDeg: avg('forwardHeadDeg'),
      torsoAngleDeg: avg('torsoAngleDeg'),
      shoulderY: avg('shoulderY'),
    };
  }

  dom.hudCalibChip.textContent = 'Calibrated';
  showToast(`Upright baseline locked for ${state.mode === 'front' ? 'Front Webcam' : 'Side Phone'} mode`);
}

// --- Main Tracking Loop ---
function tick(nowMs) {
  if (state.source === 'idle') return;
  state.rafId = requestAnimationFrame(tick);
  if (state.paused) return;

  let landmarks = null;

  if (state.source === 'demo') {
    landmarks = generateDemoLandmarks(nowMs / 1000);
  } else if (state.source === 'camera' && state.poseLandmarker && dom.video.readyState >= 2) {
    if (dom.video.currentTime !== state.lastVideoTime) {
      state.lastVideoTime = dom.video.currentTime;
      const result = state.poseLandmarker.detectForVideo(dom.video, nowMs);
      if (result?.landmarks?.length > 0) {
        landmarks = result.landmarks[0];
      }
    } else {
      return;
    }
  }

  if (landmarks) {
    const evalRes = evaluatePosture(landmarks);
    if (state.calibrating) {
      const pct = Math.min(100, (state.calibSamples.length / 22) * 100);
      dom.calibBarFill.style.width = `${pct}%`;
      if (state.calibSamples.length >= 22) {
        finishCalibration();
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
      // Fallback to CPU WebAssembly delegate if WebGL is unavailable
      state.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    }

    dom.fpsReadout.textContent = 'Engine: MediaPipe Pose (Local WASM)';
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
        facingMode: state.mode === 'front' ? 'user' : 'environment',
        width: { ideal: 960 },
        height: { ideal: 600 },
      },
      audio: false,
    });

    state.stream = stream;
    dom.video.srcObject = stream;
    dom.video.classList.toggle('no-mirror', state.mode === 'side');
    await dom.video.play();

    syncCanvasSize();
    state.source = 'camera';
    state.paused = false;
    state.lastSampleTime = performance.now();
    dom.demoStrip.classList.add('hidden');
    setControlsActive(true);
    dom.hudCalibChip.textContent = state.baseline[state.mode] ? 'Calibrated' : 'Click Calibrate';
    state.rafId = requestAnimationFrame(tick);
    showToast('Camera active — running 100% locally in your browser');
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
  dom.fpsReadout.textContent = 'Engine: Interactive Biomechanical Demo';
  dom.hudCalibChip.textContent = state.baseline[state.mode] ? 'Calibrated' : 'Demo baseline';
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
  state.calibrating = false;
  dom.calibOverlay.classList.add('hidden');
  dom.stageCueBanner.classList.add('hidden');
  dom.demoStrip.classList.add('hidden');
  dom.pauseBtn.textContent = 'Pause';
  dom.hudDot.className = 'hud-dot idle';
  dom.hudStatusText.textContent = 'Standby';
  setControlsActive(false);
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

function setMode(mode) {
  if (state.mode === mode) return;
  state.mode = mode;
  dom.modeFrontBtn.setAttribute('aria-pressed', String(mode === 'front'));
  dom.modeSideBtn.setAttribute('aria-pressed', String(mode === 'side'));

  if (mode === 'front') {
    dom.stageModeTitle.textContent = 'Front Webcam Monitor';
    dom.viewMethodTag.textContent = 'Front geometry';
    dom.emptyTitle.textContent = 'Ready for Front Webcam tracking';
    dom.emptyDesc.textContent =
      'Tracks head elevation, screen creep, and shoulder tilt using your laptop camera. Click Calibrate once while sitting tall.';
    dom.sig1Name.textContent = 'Head Elevation';
    dom.sig2Name.textContent = 'Screen Distance';
    dom.sig3Name.textContent = 'Shoulder Level';
  } else {
    dom.stageModeTitle.textContent = 'Side Phone Monitor';
    dom.viewMethodTag.textContent = 'Side profile CVA';
    dom.emptyTitle.textContent = 'Ready for Side Phone tracking';
    dom.emptyDesc.textContent =
      'Prop your phone to your left or right side. Tracks forward-head angle, upper-back rounding, and airway openness.';
    dom.sig1Name.textContent = 'Cervical Alignment';
    dom.sig2Name.textContent = 'Thoracic / Back Stack';
    dom.sig3Name.textContent = 'Airway & Rib Opening';
  }

  dom.video.classList.toggle('no-mirror', mode === 'side');
  dom.hudCalibChip.textContent = state.baseline[mode] ? 'Calibrated' : 'Not calibrated';
  state.liveScore = null;
}

function exportCsv() {
  const rows = [
    ['Time', 'Mode', 'Primary Cue', 'Lowest Score', 'Duration (s)'],
    ...state.episodes.map((e) => [e.time, state.mode, e.cause, e.minScore, e.durationSec]),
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
dom.modeFrontBtn.addEventListener('click', () => setMode('front'));
dom.modeSideBtn.addEventListener('click', () => setMode('side'));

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

dom.pauseBtn.addEventListener('click', () => {
  state.paused = !state.paused;
  dom.pauseBtn.textContent = state.paused ? 'Resume' : 'Pause';
  dom.hudStatusText.textContent = state.paused ? 'Paused' : 'Tracking';
});

dom.stopBtn.addEventListener('click', stopTracking);

// Demo preset pills
dom.demoStrip.querySelectorAll('[data-demo]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.demoPreset = btn.dataset.demo;
    dom.demoStrip.querySelectorAll('[data-demo]').forEach((b) => {
      b.setAttribute('aria-pressed', String(b === btn));
    });
  });
});

// Alert settings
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
  if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    // Keep light default unless user toggles, matching crisp clinical-wellness look
  }
  initChart();
  window.appReady = true;
});
