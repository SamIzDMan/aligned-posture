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
      roll = 0,
      yaw = 0,
    } = opts;
    const n = () => gauss(rand) * noise;
    const zn = () => gauss(rand) * worldZNoiseM;
    const lm = blankLm();
    const worldLm = blankLm();
    const scale = shW / 0.34;
    const yawScale = Math.max(0.55, Math.cos(yaw));
    const earHalf = 0.07 * scale * (1 + posFwd * 0.24) * yawScale;
    const eyeHalf = earHalf / 1.75;
    const drop = (headDrop + posFwd * 0.065) * scale;
    const tilt = posFwd * 0.01;
    const neck = 0.25 * scale;
    const faceCy = shY - neck + drop;
    const rot = (x, y) => {
      const dx = x - cx;
      const dy = y - faceCy;
      return {
        x: cx + dx * Math.cos(roll) - dy * Math.sin(roll) + Math.sin(yaw) * 0.035 * scale + n(),
        y: faceCy + dx * Math.sin(roll) + dy * Math.cos(roll) + n(),
      };
    };

    // Real Pose Landmarker Lite ears sit inside the head: ear span is about
    // 1.75 times both the eye span and the eye-to-mouth distance.
    const eyeMouthY = ((0.14 * scale * 16) / 9) / 1.75;
    const nose = rot(cx + Math.sin(yaw) * 0.055 * scale, faceCy);
    const lEye = rot(cx - eyeHalf + Math.sin(yaw) * 0.012 * scale, faceCy - eyeMouthY * 0.28);
    const rEye = rot(cx + eyeHalf + Math.sin(yaw) * 0.012 * scale, faceCy - eyeMouthY * 0.28);
    const lEar = rot(cx - earHalf - Math.max(0, Math.sin(yaw)) * 0.018 * scale, faceCy - eyeMouthY * 0.22);
    const rEar = rot(cx + earHalf - Math.min(0, Math.sin(yaw)) * 0.018 * scale, faceCy - eyeMouthY * 0.22);
    const lMouth = rot(cx - eyeHalf * 0.65, faceCy + eyeMouthY * 0.72);
    const rMouth = rot(cx + eyeHalf * 0.65, faceCy + eyeMouthY * 0.72);
    lm[0] = { ...nose, z: -0.14 - posFwd * 0.09, visibility: 0.98 };
    lm[2] = { ...lEye, z: -0.13 - posFwd * 0.09, visibility: 0.98 };
    lm[5] = { ...rEye, z: -0.13 - posFwd * 0.09, visibility: 0.98 };
    lm[7] = { ...lEar, z: -0.04, visibility: 0.96 };
    lm[8] = { ...rEar, z: -0.04, visibility: 0.96 };
    lm[9] = { ...lMouth, z: -0.12, visibility: 0.95 };
    lm[10] = { ...rMouth, z: -0.12, visibility: 0.95 };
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
    state.lowConfidence = false;
    state.cantJudge = false;
    state.shoulderTrackLevel = 'ok';
    state.shoulderTrackPending = null;
    state.shoulderTrackHold = 0;
    state.headOutlineSmooth = null;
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
    let sawCantJudge = false;
    let sawRecalibrateHint = false;
    let confidenceFlips = 0;
    let lastConfidence = null;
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
      const cantJudge = Boolean(evalRes.cantJudge || evalRes.issue === "Can't judge");
      if (cantJudge) sawCantJudge = true;
      const scoredNow = evalRes.score;
      if (scoredNow !== null && scoredNow !== undefined) {
        liveScore = liveScore === null ? scoredNow : liveScore * 0.91 + scoredNow * 0.09;
      }
      const rounded = liveScore === null ? 0 : Math.round(liveScore);
      if (!cantJudge) postureState = postureFromScore(postureState, rounded);
      if (evalRes.adjusting || evalRes.issue === 'Adjusting' || state.positionAdjusting) sawAdjusting = true;
      if (evalRes.lowConfidence) sawLowConfidence = true;
      if (evalRes.suggestRecalibrate) sawRecalibrateHint = true;
      if (state.lowConfidence) sawLowConfidence = true;
      if (state.suggestRecalibrate) sawRecalibrateHint = true;
      const confidenceKey = cantJudge ? 'cant' : evalRes.lowConfidence ? 'low' : 'ok';
      if (tSec >= (spec.scoreFromSec || 4)) {
        if (lastConfidence && lastConfidence !== confidenceKey) confidenceFlips += 1;
        lastConfidence = confidenceKey;
        scoredFrames += 1;
        if (!cantJudge) {
          scores.push(rounded);
          minScore = Math.min(minScore, rounded);
          maxScore = Math.max(maxScore, rounded);
          if (rounded >= 80) alignedFrames += 1;
        }
        issues[evalRes.issue] = (issues[evalRes.issue] || 0) + 1;
        const lab = evalRes.signals?.[0]?.label || '';
        labels[lab] = (labels[lab] || 0) + 1;
      }

      const sec = Math.floor(tSec);
      if (sec !== lastSecond) {
        lastSecond = sec;
        const suppressAlert = Boolean(
          lastEval?.lowConfidence || lastEval?.cantJudge || lastEval?.issue === "Can't judge" || state.lowConfidence
        );
        if (postureState === 'slouch' && !suppressAlert) {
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
      lastScore: lastEval && lastEval.score !== null && lastEval.score !== undefined ? Math.round(lastEval.score) : null,
      lastCantJudge: Boolean(lastEval?.cantJudge || lastEval?.issue === "Can't judge"),
      issues,
      labels,
      sawAdjusting,
      sawLowConfidence,
      sawCantJudge,
      confidenceFlips,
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
    {
      name: 'low_framing_upright_5min',
      durationSec: 300,
      seed: 201,
      poseAt: () => ({
        ...UPRIGHT,
        shY: 0.945,
        shW: 0.42,
        shVis: 0.92,
        hipY: 1.08,
        hipVis: 0.05,
      }),
      expect: { maxAlerts: 0, minMeanScore: 85, minAlignedPct: 90, minEndScore: 80, requireNormalConfidence: true },
    },
    {
      name: 'low_framing_quick_forward',
      durationSec: 40,
      seed: 211,
      poseAt: (t) => ({
        ...UPRIGHT,
        shY: 0.94,
        shW: 0.42,
        shVis: 0.92,
        hipY: 1.08,
        hipVis: 0.05,
        posFwd: t >= 12 ? 0.82 : 0.02,
      }),
      expect: { minAlerts: 1, maxEndScore: 70 },
    },
    {
      name: 'low_framing_gradual_slouch',
      durationSec: 160,
      seed: 221,
      scoreFromSec: 8,
      poseAt: (t) => {
        const start = 20;
        const end = 150;
        let posFwd = 0.02;
        if (t > start) posFwd = 0.02 + Math.min(1, (t - start) / (end - start)) * 0.78;
        return {
          ...UPRIGHT,
          shY: 0.95,
          shW: 0.42,
          shVis: 0.9,
          hipY: 1.08,
          hipVis: 0.05,
          posFwd,
        };
      },
      expect: { minAlerts: 1, maxEndScore: 70 },
    },
    {
      name: 'low_framing_lean_in',
      durationSec: 40,
      seed: 231,
      poseAt: (t) => ({
        ...UPRIGHT,
        shY: t >= 12 ? 0.955 : 0.94,
        shW: t >= 12 ? 0.435 : 0.42,
        shVis: 0.92,
        hipY: 1.08,
        hipVis: 0.05,
        posFwd: t >= 12 ? 0.7 : 0.02,
      }),
      expect: { minAlerts: 1, maxEndScore: 72 },
    },
    {
      name: 'shoulder_threshold_hover',
      durationSec: 40,
      seed: 241,
      poseAt: (t) => ({
        ...UPRIGHT,
        shY: 0.9 + 0.018 * Math.sin(t * 7.5),
        shW: 0.42,
        shVis: 0.9,
        hipY: 1.12,
        hipVis: 0.04,
      }),
      expect: { maxAlerts: 0, maxConfidenceFlips: 1, minMeanScore: 80 },
    },
    {
      name: 'shoulders_out_of_frame',
      durationSec: 30,
      seed: 251,
      poseAt: () => ({
        ...UPRIGHT,
        shY: 1.06,
        shW: 0.44,
        shVis: 0.42,
        hipY: 1.2,
        hipVis: 0.02,
      }),
      expect: { maxAlerts: 0, requireCantJudge: true, forbidHighScore: true },
    },
    {
      name: 'chair_move_low_framing',
      durationSec: 40,
      seed: 261,
      poseAt: (t) => {
        const moved = t >= 12;
        const scale = moved ? 1.18 : 1;
        return {
          ...UPRIGHT,
          shY: moved ? 0.96 : 0.93,
          shW: 0.42 * scale,
          shVis: 0.92,
          hipY: 1.1,
          hipVis: 0.04,
        };
      },
      expect: { maxAlerts: 0, minEndScore: 80, requireAdjusting: true, requireNormalConfidence: true },
    },
  ];

  function toIso(lm) {
    const aspect = 16 / 9;
    return lm.map((pt) => (pt ? { ...pt, x: pt.x * aspect, y: pt.y } : pt));
  }

  function currentOutline(lm) {
    const iso = toIso(lm);
    if (typeof api.computeHeadOutline === 'function') return api.computeHeadOutline(iso, null);
    const nose = iso[0];
    const lEar = iso[7];
    const rEar = iso[8];
    const lEye = iso[2];
    const rEye = iso[5];
    const rx = Math.max(0.04, Math.abs(rEar.x - lEar.x) * 0.55);
    const rotation = Math.atan2(rEye.y - lEye.y, rEye.x - lEye.x);
    return {
      cx: nose.x,
      cy: nose.y - 0.008,
      rx,
      ry: rx * 1.22,
      rotation,
    };
  }

  function pointInOutline(pt, outline, pad = 1.04) {
    const dx = pt.x - outline.cx;
    const dy = pt.y - outline.cy;
    const c = Math.cos(outline.rotation || 0);
    const s = Math.sin(outline.rotation || 0);
    const lx = dx * c + dy * s;
    const ly = -dx * s + dy * c;
    return (lx / (outline.rx * pad)) ** 2 + (ly / (outline.ry * pad)) ** 2 <= 1;
  }

  function runOutlineChecks() {
    const rand = mulberry32(301);
    const poses = [
      { name: 'outline_upright', opts: { ...UPRIGHT, noise: 0 } },
      { name: 'outline_turn_left', opts: { ...UPRIGHT, noise: 0, yaw: -0.35 } },
      { name: 'outline_turn_right', opts: { ...UPRIGHT, noise: 0, yaw: 0.35 } },
      { name: 'outline_tilted', opts: { ...UPRIGHT, noise: 0, roll: 0.22 } },
      { name: 'outline_close', opts: { ...UPRIGHT, noise: 0, shW: 0.44, shY: 0.62 } },
    ];
    return poses.map((pose) => {
      const frame = makeFrontFrame(pose.opts, rand);
      const lm = toIso(frame.landmarks);
      const outline = currentOutline(frame.landmarks);
      const earMid = { x: (lm[7].x + lm[8].x) / 2, y: (lm[7].y + lm[8].y) / 2 };
      const eyeMid = { x: (lm[2].x + lm[5].x) / 2, y: (lm[2].y + lm[5].y) / 2 };
      const mouthMid = { x: (lm[9].x + lm[10].x) / 2, y: (lm[9].y + lm[10].y) / 2 };
      const eyeMouth = Math.hypot(mouthMid.x - eyeMid.x, mouthMid.y - eyeMid.y);
      const upX = eyeMid.x - mouthMid.x;
      const upY = eyeMid.y - mouthMid.y;
      const upLen = Math.max(1e-6, Math.hypot(upX, upY));
      const crown = {
        x: eyeMid.x + (upX / upLen) * eyeMouth * 1.7,
        y: eyeMid.y + (upY / upLen) * eyeMouth * 1.7,
      };
      const chin = {
        x: mouthMid.x - (upX / upLen) * eyeMouth * 0.75,
        y: mouthMid.y - (upY / upLen) * eyeMouth * 0.75,
      };
      const needed = [lm[2], lm[5], lm[7], lm[8], lm[9], lm[10], crown];
      const missing = needed.filter((pt) => !pointInOutline(pt, outline)).length;
      const earSpan = Math.hypot(lm[8].x - lm[7].x, lm[8].y - lm[7].y);
      const centerOff = Math.hypot(outline.cx - earMid.x, outline.cy - earMid.y);
      const centerFar = centerOff > earSpan * 0.32;
      const width = outline.rx * 2;
      const height = outline.ry * 2;
      const tooWide = width > earSpan * 1.5;
      const tooNarrow = width < earSpan * 1.2;
      const tooTall = height > earSpan * 2.35;
      const aspect = height / Math.max(1e-6, width);
      const badAspect = aspect < 1.2 || aspect > 1.7;
      const bottomPastChin = !pointInOutline(chin, outline, 1.18);
      const failCount =
        missing +
        (centerFar ? 1 : 0) +
        (tooWide ? 1 : 0) +
        (tooNarrow ? 1 : 0) +
        (tooTall ? 1 : 0) +
        (badAspect ? 1 : 0) +
        (bottomPastChin ? 1 : 0);
      return {
        name: pose.name,
        durationSec: 0,
        meanScore: failCount === 0 ? 100 : 0,
        minScore: failCount === 0 ? 100 : 0,
        maxScore: 100,
        alignedPct: failCount === 0 ? 100 : 0,
        alertCount: 0,
        lastIssue: failCount === 0 ? 'Aligned' : 'Outline miss',
        lastLabel: failCount + ' outline checks failed',
        lastScore: failCount === 0 ? 100 : 0,
        outline,
        missing: failCount,
        centerFar,
        centerOff,
        expect: { requireOutlineEnclosure: true },
      };
    });
  }

  function runBaselineSizeCheck() {
    resetTracking();
    const rand = mulberry32(401);
    for (let i = 0; i < 30; i++) {
      const frame = makeFrontFrame({ ...UPRIGHT, noise: 0 }, rand);
      evaluatePosture(frame.landmarks, frame.worldLandmarks, i * 62);
    }
    const base = state.baseline.front;
    const upright = toIso(makeFrontFrame({ ...UPRIGHT, noise: 0 }, rand).landmarks);
    const lean = toIso(makeFrontFrame({ ...UPRIGHT, noise: 0, posFwd: 0.7, shW: 0.355 }, rand).landmarks);
    const measure = (lm) => {
      const outline = api.computeHeadOutline(lm, null);
      const shSpan = Math.hypot(lm[12].x - lm[11].x, lm[12].y - lm[11].y);
      const earSpan = Math.hypot(lm[8].x - lm[7].x, lm[8].y - lm[7].y);
      const baseEar = (base?.headToShoulderRatio ?? 0.41) * shSpan;
      const liveOverBase = outline.rx / Math.max(1e-6, outline.rx * (baseEar / earSpan));
      const baseRx = outline.rx * (baseEar / earSpan);
      const usesSameFactor = Math.abs(baseRx - baseEar * 0.68) <= baseEar * 0.08;
      return { liveOverBase, usesSameFactor };
    };
    const atBase = measure(upright);
    const leaned = measure(lean);
    const fail =
      !base ||
      Math.abs(atBase.liveOverBase - 1) > 0.08 ||
      leaned.liveOverBase < 1.12 ||
      !atBase.usesSameFactor ||
      !leaned.usesSameFactor;
    return {
      name: 'outline_baseline_size_ratio',
      durationSec: 0,
      meanScore: fail ? 0 : 100,
      minScore: fail ? 0 : 100,
      maxScore: 100,
      alignedPct: fail ? 0 : 100,
      alertCount: 0,
      lastIssue: fail ? 'Baseline oval mismatch' : 'Aligned',
      lastLabel: 'base ' + atBase.liveOverBase.toFixed(2) + ' lean ' + leaned.liveOverBase.toFixed(2),
      lastScore: fail ? 0 : 100,
      missing: fail ? 1 : 0,
      expect: { requireOutlineEnclosure: true },
    };
  }

  function runCameraPoseFixtures() {
    // Real Pose Landmarker Lite landmarks in display pixels. No photo is stored.
    const fixtures = [
      {
        name: 'outline_fixture_a',
        pts: { 0: [590.3, 453.0], 2: [536.9, 388.0], 5: [662.2, 398.1], 7: [500.8, 419.2], 8: [730.7, 428.9], 9: [552.2, 522.4], 10: [640.0, 526.2] },
        target: { cx: 628, cy: 381, rx: 176, ry: 256 },
      },
      {
        name: 'outline_fixture_b',
        pts: { 0: [618.1, 459.4], 2: [572.2, 406.4], 5: [686.7, 417.1], 7: [525.2, 431.6], 8: [746.1, 447.6], 9: [583.6, 518.4], 10: [658.0, 527.7] },
        target: { cx: 654, cy: 402, rx: 150, ry: 211 },
      },
      {
        name: 'outline_fixture_c',
        pts: { 0: [612.3, 441.8], 2: [571.3, 383.9], 5: [684.9, 395.1], 7: [528.9, 407.3], 8: [750.8, 423.1], 9: [581.6, 500.5], 10: [650.1, 510.2] },
        target: { cx: 664, cy: 383, rx: 145, ry: 219 },
      },
    ];
    return fixtures.map((fixture) => {
      const lm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 0.05 }));
      for (const [idx, xy] of Object.entries(fixture.pts)) {
        lm[idx] = { x: xy[0], y: xy[1], visibility: 1 };
      }
      const outline = api.computeHeadOutline(lm, null);
      const t = fixture.target;
      const centerOk =
        outline &&
        Math.abs(outline.cx - t.cx) <= t.rx * 2 * 0.08 &&
        Math.abs(outline.cy - t.cy) <= t.ry * 2 * 0.08;
      const radiiOk =
        outline &&
        Math.abs(outline.rx - t.rx) <= t.rx * 0.13 &&
        Math.abs(outline.ry - t.ry) <= t.ry * 0.13;
      const fail = !centerOk || !radiiOk;
      return {
        name: fixture.name,
        durationSec: 0,
        meanScore: fail ? 0 : 100,
        minScore: fail ? 0 : 100,
        maxScore: 100,
        alignedPct: fail ? 0 : 100,
        alertCount: 0,
        lastIssue: fail ? 'Outline fixture miss' : 'Aligned',
        lastLabel: outline
          ? outline.cx.toFixed(1) + ',' + outline.cy.toFixed(1) + ',' + outline.rx.toFixed(1) + ',' + outline.ry.toFixed(1)
          : 'none',
        lastScore: fail ? 0 : 100,
        outline,
        missing: fail ? 1 : 0,
        expect: { requireOutlineEnclosure: true },
      };
    });
  }

  window.__runSyntheticSuite = () =>
    cases.map(runCase).concat(runOutlineChecks(), [runBaselineSizeCheck()], runCameraPoseFixtures());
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
  if (exp.requireNormalConfidence && result.sawLowConfidence) {
    failures.push('visible in-frame shoulders were marked low confidence');
  }
  if (exp.requireNormalConfidence && result.sawCantJudge) {
    failures.push('visible in-frame shoulders were marked unable to judge');
  }
  if (exp.maxConfidenceFlips != null && (result.confidenceFlips || 0) > exp.maxConfidenceFlips) {
    failures.push(`confidence flipped ${result.confidenceFlips} times`);
  }
  if (exp.requireCantJudge && !result.lastCantJudge) {
    failures.push('out-of-frame shoulders did not show Can\'t judge');
  }
  if (exp.forbidHighScore && result.lastScore !== null && result.lastScore >= 80) {
    failures.push(`can't-judge score stayed high at ${result.lastScore}`);
  }
  if (exp.requireOutlineEnclosure && (result.missing || 0) > 0) {
    failures.push(`${result.missing} outline checks failed`);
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
