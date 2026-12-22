#!/usr/bin/env node
/**
 * Repeatable synthetic-landmark posture tests.
 *
 * These sequences are generated in-page from geometric poses plus seeded noise.
 * They exercise scoring, baseline, depth, and reposition logic. They do not
 * prove real-camera accuracy.
 *
 * Usage:
 *   node tests/synthetic-posture.mjs
 *   node tests/synthetic-posture.mjs --root /path/to/checkout --label main
 */
import { createServer } from 'node:http';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const args = process.argv.slice(2);
const argVal = (flag, fallback) => {
  const i = args.indexOf(flag);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};

const ROOT = resolve(argVal('--root', join(__dirname, '..')));
const LABEL = argVal('--label', 'branch');
const OUT = argVal('--out', join(ROOT, 'tests', `results-${LABEL}.json`));
const CHROME = process.env.CHROME_PATH || '/usr/bin/google-chrome';
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.webmanifest': 'application/manifest+json',
};

function startStaticServer(root) {
  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', 'http://127.0.0.1');
      let path = decodeURIComponent(url.pathname);
      if (path === '/') path = '/index.html';
      const file = join(root, path);
      if (!file.startsWith(root)) {
        res.writeHead(403);
        res.end();
        return;
      }
      const body = await readFile(file);
      res.writeHead(200, { 'content-type': MIME[extname(file)] || 'application/octet-stream' });
      res.end(body);
    } catch {
      res.writeHead(404);
      res.end('not found');
    }
  });
  return new Promise((resolvePromise) => {
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolvePromise({ server, port });
    });
  });
}

async function waitForJson(url, tries = 50) {
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
    } catch {
      // Chrome is still starting.
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

class Cdp {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = [];
  }
  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolvePromise, reject) => {
      this.ws.addEventListener('open', resolvePromise);
      this.ws.addEventListener('error', reject);
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(typeof ev.data === 'string' ? ev.data : ev.data.toString());
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve: res, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else res(msg.result);
      } else {
        for (const fn of this.listeners) fn(msg);
      }
    });
  }
  send(method, params = {}) {
    const id = this.nextId++;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((resolvePromise, reject) => {
      this.pending.set(id, { resolve: resolvePromise, reject });
    });
  }
  on(fn) {
    this.listeners.push(fn);
  }
  close() {
    this.ws.close();
  }
}

const PAGE_SCRIPT = String.raw`
(() => {
  const api = window.__aligned;
  if (!api) throw new Error('window.__aligned missing');
  const { state, evaluatePosture } = api;

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function rand() {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rand) {
    const u = Math.max(1e-9, rand());
    const v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function blankLm() {
    return Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, z: 0, visibility: 0.05 }));
  }

  function makeFrontFrame(opts, rand) {
    const {
      cx = 0.5,
      shY = 0.58,
      shW = 0.34,
      posFwd = 0,
      headDrop = 0,
      noise = 0.0035,
      worldZNoiseM = 0.011,
      shVis = 0.98,
      hipVis = 0.2,
      hipY = 0.92,
    } = opts;
    const n = () => gauss(rand) * noise;
    const zn = () => gauss(rand) * worldZNoiseM;
    const lm = blankLm();
    const worldLm = blankLm();
    const scale = shW / 0.34;
    const earHalf = 0.07 * scale * (1 + posFwd * 0.24);
    const eyeHalf = earHalf * 0.48;
    const drop = (headDrop + posFwd * 0.065) * scale;
    const tilt = posFwd * 0.01;
    const neck = 0.25 * scale;

    lm[0] = { x: cx + n(), y: shY - neck + drop + n(), z: -0.14 - posFwd * 0.09, visibility: 0.98 };
    lm[2] = { x: cx - eyeHalf + n(), y: shY - neck - 0.02 * scale + drop + n(), z: -0.13 - posFwd * 0.09, visibility: 0.98 };
    lm[5] = { x: cx + eyeHalf + n(), y: shY - neck - 0.02 * scale + drop + n(), z: -0.13 - posFwd * 0.09, visibility: 0.98 };
    lm[7] = { x: cx - earHalf + n(), y: shY - neck - 0.01 * scale + drop + n(), z: -0.04, visibility: 0.96 };
    lm[8] = { x: cx + earHalf + n(), y: shY - neck - 0.01 * scale + drop + n(), z: -0.04, visibility: 0.96 };
    lm[9] = { x: cx - eyeHalf * 0.65 + n(), y: shY - neck + 0.035 * scale + drop + n(), z: -0.12, visibility: 0.95 };
    lm[10] = { x: cx + eyeHalf * 0.65 + n(), y: shY - neck + 0.035 * scale + drop + n(), z: -0.12, visibility: 0.95 };
    lm[11] = { x: cx - shW / 2 + n(), y: shY - tilt + n(), z: 0, visibility: shVis };
    lm[12] = { x: cx + shW / 2 + n(), y: shY + tilt + n(), z: 0, visibility: shVis };
    const elbHalf = (shW / 2) * (1.12 - posFwd * 0.16);
    lm[13] = { x: cx - elbHalf + n(), y: shY + 0.22 * scale + n(), z: 0.04, visibility: shY > 0.82 ? 0.15 : 0.9 };
    lm[14] = { x: cx + elbHalf + n(), y: shY + 0.22 * scale + n(), z: 0.04, visibility: shY > 0.82 ? 0.15 : 0.9 };
    lm[23] = { x: cx - 0.11, y: hipY, z: 0, visibility: hipVis };
    lm[24] = { x: cx + 0.11, y: hipY, z: 0, visibility: hipVis };

    worldLm[0] = { x: 0, y: -0.24, z: -(0.14 + posFwd * 0.09) + zn(), visibility: 0.98 };
    worldLm[11] = { x: -0.18, y: 0, z: -posFwd * 0.04 + zn(), visibility: shVis };
    worldLm[12] = { x: 0.18, y: 0, z: -posFwd * 0.04 + zn(), visibility: shVis };
    worldLm[13] = { x: -0.21, y: 0.26, z: 0.02 + zn(), visibility: 0.9 };
    worldLm[14] = { x: 0.21, y: 0.26, z: 0.02 + zn(), visibility: 0.9 };
    return { landmarks: lm, worldLandmarks: worldLm };
  }

  function resetTracking() {
    state.source = 'demo';
    state.activeView = 'front';
    state.modePreference = 'front';
    state.autoAdapt = true;
    state.pendingRecalibrate = false;
    state.baseline.front = null;
    state.baseline.side = null;
    state.decisionModel.front = null;
    state.decisionModel.side = null;
    state.initAssessSamples = { front: [], side: [] };
    state.rollingHistory = { front: [], side: [] };
    state.shiftSamples = [];
    state.lastAnchor = null;
    state.lastHistoryPushAt = 0;
    state.lastPeriodicAssessAt = 0;
    state.assessmentCount = 0;
    state.downwardPitchSince = null;
    state.depthEnabled = true;
    state.depthReady = false;
    state.latestDepthGap = null;
    state.lastDepthAt = 0;
    state.liveScore = null;
    state.postureState = 'idle';
    state.primaryIssue = '';
    state.alertCount = 0;
    state.slouchStreakSec = 0;
    state.lastAlertAt = 0;
    state.activeEpisode = null;
    state.alerts.graceSec = 6;
    state.alerts.cooldownSec = 20;
    state.alerts.sensitivity = 2;
    state.tunedAspect = 16 / 9;
    if (typeof api.resetHarness === 'function') api.resetHarness();
  }

  function postureFromScore(prev, rounded) {
    let pState = prev;
    if (pState === 'idle') pState = rounded >= 80 ? 'aligned' : rounded >= 55 ? 'drift' : 'slouch';
    else if (pState === 'aligned') {
      if (rounded < 54) pState = 'slouch';
      else if (rounded < 78) pState = 'drift';
    } else if (pState === 'drift') {
      if (rounded >= 83) pState = 'aligned';
      else if (rounded < 54) pState = 'slouch';
    } else if (pState === 'slouch') {
      if (rounded >= 83) pState = 'aligned';
      else if (rounded >= 60) pState = 'drift';
    }
    return pState;
  }

  function runCase(spec) {
    resetTracking();
    const rand = mulberry32(spec.seed || 1);
    const fps = spec.fps || 16;
    const dt = 1000 / fps;
    const durationMs = spec.durationSec * 1000;
    let liveScore = null;
    let postureState = 'idle';
    let slouchStreakSec = 0;
    let lastAlertAt = -1e12;
    let alertCount = 0;
    let lastSecond = -1;
    const scores = [];
    const issues = {};
    const labels = {};
    let minScore = 100;
    let maxScore = 0;
    let alignedFrames = 0;
    let scoredFrames = 0;
    let lastEval = null;
    let sawAdjusting = false;
    let sawLowConfidence = false;
    let sawRecalibrateHint = false;
    let baselineAtLock = null;

    for (let t = 0; t <= durationMs; t += dt) {
      const tSec = t / 1000;
      const pose = spec.poseAt(tSec, rand);
      if (pose.lockBaseline && state.baseline.front && state.autoAdapt) {
        state.autoAdapt = false;
        baselineAtLock = JSON.parse(JSON.stringify(state.baseline.front));
      }
      if (pose.depthReady) {
        state.depthReady = true;
        if (pose.depthGap !== undefined && pose.depthGap !== null) {
          const due = t - (state._testLastDepthAt || 0) >= 2200 || !state._testLastDepthAt;
          if (due) {
            state.latestDepthGap = pose.depthGap;
            state.lastDepthAt = t;
            state._testLastDepthAt = t;
            if (typeof api.ingestDepthGap === 'function') api.ingestDepthGap(pose.depthGap, t);
          }
        }
      } else {
        state.depthReady = false;
      }

      const frame = makeFrontFrame(pose, rand);
      if (pose.dropFrame) continue;
      const evalRes = evaluatePosture(frame.landmarks, frame.worldLandmarks, t);
      if (!evalRes) continue;
      lastEval = evalRes;
      liveScore = liveScore === null ? evalRes.score : liveScore * 0.91 + evalRes.score * 0.09;
      const rounded = Math.round(liveScore);
      postureState = postureFromScore(postureState, rounded);
      if (evalRes.adjusting || evalRes.issue === 'Adjusting' || state.positionAdjusting) sawAdjusting = true;
      if (evalRes.lowConfidence) sawLowConfidence = true;
      if (evalRes.suggestRecalibrate) sawRecalibrateHint = true;
      if (state.lowConfidence) sawLowConfidence = true;
      if (state.suggestRecalibrate) sawRecalibrateHint = true;

      if (tSec >= (spec.scoreFromSec || 4)) {
        scoredFrames += 1;
        scores.push(rounded);
        minScore = Math.min(minScore, rounded);
        maxScore = Math.max(maxScore, rounded);
        if (rounded >= 80) alignedFrames += 1;
        issues[evalRes.issue] = (issues[evalRes.issue] || 0) + 1;
        const lab = evalRes.signals?.[0]?.label || '';
        labels[lab] = (labels[lab] || 0) + 1;
      }

      const sec = Math.floor(tSec);
      if (sec !== lastSecond) {
        lastSecond = sec;
        if (postureState === 'slouch') {
          slouchStreakSec += 1;
          const cooldownPassed = (t - lastAlertAt) / 1000 >= state.alerts.cooldownSec;
          if (slouchStreakSec >= state.alerts.graceSec && cooldownPassed) {
            alertCount += 1;
            lastAlertAt = t;
          }
        } else {
          slouchStreakSec = 0;
        }
      }
    }

    const mean = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : 0;
    const lockedUnchanged =
      !baselineAtLock ||
      !state.baseline.front ||
      Math.abs((state.baseline.front.eyeToShoulderRatio || 0) - (baselineAtLock.eyeToShoulderRatio || 0)) < 1e-6;

    return {
      name: spec.name,
      durationSec: spec.durationSec,
      meanScore: Math.round(mean * 10) / 10,
      minScore,
      maxScore,
      alignedPct: scoredFrames ? Math.round((alignedFrames / scoredFrames) * 1000) / 10 : 0,
      alertCount,
      lastIssue: lastEval?.issue || null,
      lastLabel: lastEval?.signals?.[0]?.label || null,
      lastScore: lastEval ? Math.round(lastEval.score) : null,
      issues,
      labels,
      sawAdjusting,
      sawLowConfidence,
      sawRecalibrateHint,
      hasBaseline: Boolean(state.baseline.front),
      depthBaseline: state.baseline.front?.localDepthGap ?? null,
      lockedUnchanged,
      expect: spec.expect,
    };
  }

  const UPRIGHT = {
    cx: 0.5,
    shY: 0.58,
    shW: 0.34,
    posFwd: 0.02,
    noise: 0.0035,
    worldZNoiseM: 0.011,
  };

  const cases = [
    {
      name: 'steady_upright_5min',
      durationSec: 300,
      seed: 11,
      poseAt: () => ({ ...UPRIGHT }),
      expect: { maxAlerts: 0, minMeanScore: 85, minAlignedPct: 90, minEndScore: 80 },
    },
    {
      name: 'depth_late_natural_gap',
      durationSec: 50,
      seed: 22,
      poseAt: (t) => ({
        ...UPRIGHT,
        depthReady: t >= 8,
        depthGap: t >= 8 ? 0.18 + 0.008 * Math.sin(t) : null,
      }),
      expect: { maxAlerts: 0, minMeanScore: 85, minAlignedPct: 85 },
    },
    {
      name: 'depth_jitter',
      durationSec: 70,
      seed: 33,
      poseAt: (t, rand) => ({
        ...UPRIGHT,
        depthReady: t >= 3,
        depthGap: t >= 3 ? 0.17 + gauss(rand) * 0.035 : null,
      }),
      expect: { maxAlerts: 0, minMeanScore: 85, minAlignedPct: 85 },
    },
    {
      name: 'world_z_jitter',
      durationSec: 70,
      seed: 44,
      poseAt: () => ({ ...UPRIGHT, worldZNoiseM: 0.016 }),
      expect: { maxAlerts: 0, minMeanScore: 85, minAlignedPct: 85 },
    },
    {
      name: 'shoulders_near_bottom_edge',
      durationSec: 45,
      seed: 55,
      poseAt: () => ({
        ...UPRIGHT,
        shY: 0.935,
        shW: 0.42,
        hipY: 1.08,
        hipVis: 0.05,
        shVis: 0.62,
        worldZNoiseM: 0.018,
      }),
      expect: { maxAlerts: 0, minMeanScore: 75, requireLowConfidenceOrAligned: true },
    },
    {
      name: 'chair_moved_closer',
      durationSec: 40,
      seed: 66,
      poseAt: (t) => {
        const moved = t >= 12;
        const scale = moved ? 1.22 : 1;
        return {
          ...UPRIGHT,
          shW: 0.34 * scale,
          shY: moved ? 0.62 : 0.58,
          cx: 0.5,
        };
      },
      expect: { maxAlerts: 0, minEndScore: 80, requireAdjusting: true },
    },
    {
      name: 'chair_moved_farther',
      durationSec: 40,
      seed: 77,
      poseAt: (t) => {
        const moved = t >= 12;
        const scale = moved ? 0.78 : 1;
        return { ...UPRIGHT, shW: 0.34 * scale, shY: moved ? 0.55 : 0.58 };
      },
      expect: { maxAlerts: 0, minEndScore: 80, requireAdjusting: true },
    },
    {
      name: 'chair_moved_sideways',
      durationSec: 40,
      seed: 88,
      poseAt: (t) => ({ ...UPRIGHT, cx: t >= 12 ? 0.64 : 0.5 }),
      expect: { maxAlerts: 0, minEndScore: 80, requireAdjusting: true },
    },
    {
      name: 'lid_tilt',
      durationSec: 40,
      seed: 99,
      poseAt: (t) => {
        const tilted = t >= 12;
        return {
          ...UPRIGHT,
          shY: tilted ? 0.66 : 0.58,
          shW: tilted ? 0.36 : 0.34,
          headDrop: tilted ? 0.012 : 0,
        };
      },
      expect: { maxAlerts: 0, minEndScore: 80, requireAdjusting: true },
    },
    {
      name: 'gradual_slouch_2_5min',
      durationSec: 160,
      seed: 101,
      scoreFromSec: 8,
      poseAt: (t) => {
        const start = 20;
        const end = 150;
        let posFwd = 0.02;
        if (t > start) posFwd = 0.02 + Math.min(1, (t - start) / (end - start)) * 0.78;
        return { ...UPRIGHT, posFwd };
      },
      expect: { minAlerts: 1, maxEndScore: 70, mustNotLearnSlouch: true },
    },
    {
      name: 'quick_forward_head',
      durationSec: 40,
      seed: 111,
      poseAt: (t) => ({ ...UPRIGHT, posFwd: t >= 12 ? 0.82 : 0.02 }),
      expect: { minAlerts: 1, maxEndScore: 70 },
    },
    {
      name: 'lean_in',
      durationSec: 40,
      seed: 121,
      poseAt: (t) => {
        if (t < 12) return { ...UPRIGHT };
        return { ...UPRIGHT, posFwd: 0.7, shW: 0.355, shY: 0.59 };
      },
      expect: { minAlerts: 1, maxEndScore: 72 },
    },
    {
      name: 'recovery_to_upright',
      durationSec: 55,
      seed: 131,
      poseAt: (t) => ({ ...UPRIGHT, posFwd: t >= 12 && t < 32 ? 0.82 : 0.02 }),
      expect: { minAlerts: 1, minEndScore: 80 },
    },
    {
      name: 'locked_baseline_slouch',
      durationSec: 50,
      seed: 141,
      poseAt: (t) => ({
        ...UPRIGHT,
        lockBaseline: t >= 8,
        posFwd: t >= 16 ? 0.8 : 0.02,
      }),
      expect: { minAlerts: 1, maxEndScore: 70, lockedUnchanged: true },
    },
    {
      name: 'isolated_bad_frames',
      durationSec: 40,
      seed: 151,
      poseAt: (t) => ({
        ...UPRIGHT,
        cx: Math.abs(t - 18) < 0.04 || Math.abs(t - 24.5) < 0.04 ? 0.72 : 0.5,
      }),
      expect: { maxAlerts: 0, minMeanScore: 85 },
    },
  ];

  window.__runSyntheticSuite = () => cases.map(runCase);
})();
`;

function judge(result) {
  const exp = result.expect || {};
  const failures = [];
  if (exp.maxAlerts != null && result.alertCount > exp.maxAlerts) {
    failures.push(`alerts ${result.alertCount} > ${exp.maxAlerts}`);
  }
  if (exp.minAlerts != null && result.alertCount < exp.minAlerts) {
    failures.push(`alerts ${result.alertCount} < ${exp.minAlerts}`);
  }
  if (exp.minMeanScore != null && result.meanScore < exp.minMeanScore) {
    failures.push(`mean ${result.meanScore} < ${exp.minMeanScore}`);
  }
  if (exp.minAlignedPct != null && result.alignedPct < exp.minAlignedPct) {
    failures.push(`alignedPct ${result.alignedPct} < ${exp.minAlignedPct}`);
  }
  if (exp.minEndScore != null && (result.lastScore ?? 0) < exp.minEndScore) {
    failures.push(`end score ${result.lastScore} < ${exp.minEndScore}`);
  }
  if (exp.maxEndScore != null && (result.lastScore ?? 100) > exp.maxEndScore) {
    failures.push(`end score ${result.lastScore} > ${exp.maxEndScore}`);
  }
  if (exp.lockedUnchanged && !result.lockedUnchanged) {
    failures.push('locked baseline changed');
  }
  if (exp.requireAdjusting && !result.sawAdjusting) {
    failures.push('did not enter an adjusting state after the position change');
  }
  if (exp.requireLowConfidenceOrAligned) {
    const aligned = result.meanScore >= 80 && result.alertCount === 0;
    if (!aligned && !result.sawLowConfidence) {
      failures.push('cropped shoulders scored confidently without a low-confidence cue');
    }
  }
  return { pass: failures.length === 0, failures };
}

async function main() {
  if (!existsSync(join(ROOT, 'index.html'))) {
    throw new Error(`No index.html in ${ROOT}`);
  }
  const { server, port } = await startStaticServer(ROOT);
  const userData = `/tmp/aligned-chrome-${LABEL}-${Date.now()}`;
  await mkdir(userData, { recursive: true });
  const chrome = spawn(
    CHROME,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--disable-dev-shm-usage',
      `--user-data-dir=${userData}`,
      '--remote-debugging-port=0',
      'about:blank',
    ],
    { stdio: ['ignore', 'pipe', 'pipe'] }
  );

  let chromeErr = '';
  chrome.stderr.on('data', (d) => {
    chromeErr += d.toString();
  });

  const debugPort = await new Promise((resolvePromise, reject) => {
    const timer = setTimeout(() => reject(new Error(`Chrome debug port not found\n${chromeErr}`)), 15000);
    const onData = (buf) => {
      const text = buf.toString();
      const m = text.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)\//);
      if (m) {
        clearTimeout(timer);
        chrome.stderr.off('data', onData);
        resolvePromise(Number(m[1]));
      }
    };
    chrome.stderr.on('data', onData);
  });

  const version = await waitForJson(`http://127.0.0.1:${debugPort}/json/version`);
  const browser = new Cdp(version.webSocketDebuggerUrl);
  await browser.connect();
  const { targetId } = await browser.send('Target.createTarget', { url: 'about:blank' });
  const targets = await waitForJson(`http://127.0.0.1:${debugPort}/json/list`);
  const pageInfo = targets.find((t) => t.id === targetId) || targets.find((t) => t.type === 'page');
  const page = new Cdp(pageInfo.webSocketDebuggerUrl);
  await page.connect();

  const consoleErrors = [];
  page.on((msg) => {
    if (msg.method === 'Runtime.consoleAPICalled' && msg.params.type === 'error') {
      const text = (msg.params.args || []).map((a) => a.value || a.description || '').join(' ');
      consoleErrors.push(text);
    }
    if (msg.method === 'Runtime.exceptionThrown') {
      consoleErrors.push(msg.params.exceptionDetails?.text || 'exception');
    }
  });

  await page.send('Runtime.enable');
  await page.send('Page.enable');
  await page.send('Page.navigate', { url: `http://127.0.0.1:${port}/index.html` });
  await page.send('Page.loadEventFired').catch(() => {});
  await new Promise((r) => setTimeout(r, 1200));

  const ready = await page.send('Runtime.evaluate', {
    expression: 'Boolean(window.appReady && window.__aligned)',
    returnByValue: true,
  });
  if (!ready.result?.value) {
    throw new Error(`App did not boot. Console: ${consoleErrors.join(' | ')}`);
  }

  await page.send('Runtime.evaluate', { expression: PAGE_SCRIPT, returnByValue: true });
  const suite = await page.send('Runtime.evaluate', {
    expression: 'window.__runSyntheticSuite()',
    returnByValue: true,
    timeout: 180000,
  });
  if (suite.exceptionDetails) {
    throw new Error(suite.exceptionDetails.text + ' ' + JSON.stringify(suite.exceptionDetails.exception));
  }
  const results = suite.result.value;
  const judged = results.map((r) => ({ ...r, ...judge(r) }));

  // Headless load + demo path for console errors.
  await page.send('Runtime.evaluate', {
    expression: `document.getElementById('start-demo-btn')?.click()`,
  });
  await new Promise((r) => setTimeout(r, 2500));
  const demoScore = await page.send('Runtime.evaluate', {
    expression: `document.getElementById('live-score-num')?.textContent || ''`,
    returnByValue: true,
  });

  const summary = {
    label: LABEL,
    root: ROOT,
    generatedAt: new Date().toISOString(),
    note: 'Synthetic landmark sequences with seeded noise. These tests do not prove real-camera accuracy.',
    consoleErrors,
    demoScore: demoScore.result?.value || null,
    passed: judged.filter((j) => j.pass).length,
    failed: judged.filter((j) => !j.pass).length,
    cases: judged.map(({ expect, issues, labels, ...rest }) => rest),
  };

  await mkdir(join(OUT, '..'), { recursive: true }).catch(() => {});
  await writeFile(OUT, JSON.stringify(summary, null, 2));

  console.log(`\nSynthetic posture suite (${LABEL})`);
  console.log('Synthetic tests do not prove real-camera accuracy.\n');
  for (const c of judged) {
    const mark = c.pass ? 'PASS' : 'FAIL';
    console.log(
      `${mark}  ${c.name.padEnd(28)} mean=${String(c.meanScore).padStart(5)} min=${String(c.minScore).padStart(3)} end=${String(c.lastScore).padStart(3)} aligned=${String(c.alignedPct).padStart(5)}% alerts=${c.alertCount}  ${c.failures.join('; ')}`
    );
  }
  console.log(`\n${summary.passed} passed, ${summary.failed} failed`);
  console.log(`Console errors: ${consoleErrors.length ? consoleErrors.join(' | ') : 'none'}`);
  console.log(`Demo score after load: ${summary.demoScore}`);
  console.log(`Wrote ${OUT}`);

  page.close();
  browser.close();
  chrome.kill('SIGKILL');
  server.close();
  if (consoleErrors.length) process.exitCode = 2;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
