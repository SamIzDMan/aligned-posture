/* export.js — 100% On-Device Exports: Share Card (PNG), 1-Page Report (PDF), and Excel Workbook (.xlsx) */

const TOOL_URL = 'https://samizdman.github.io/aligned-posture/';
const TOOL_URL_SHORT = 'samizdman.github.io/aligned-posture';
const JSPDF_CDN = 'https://cdn.jsdelivr.net/npm/jspdf@2.5.2/dist/jspdf.umd.min.js';
const XLSX_CDN = 'https://cdn.jsdelivr.net/npm/xlsx@0.18.5/dist/xlsx.full.min.js';

const loadedScripts = new Map();

function loadExternalScript(url) {
  if (loadedScripts.has(url)) return loadedScripts.get(url);
  const promise = new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = url;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => {
      loadedScripts.delete(url);
      reject(new Error(`Failed to load ${url}`));
    };
    document.head.appendChild(script);
  });
  loadedScripts.set(url, promise);
  return promise;
}

function formatDurationHuman(totalSec) {
  const s = Math.max(0, Math.round(totalSec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

function formatShortTime(tsMs, includeSeconds = false) {
  return new Date(tsMs).toLocaleTimeString([], {
    hour: 'numeric',
    minute: '2-digit',
    ...(includeSeconds ? { second: '2-digit' } : {}),
  });
}

function formatDateStamp(tsMs) {
  const d = new Date(tsMs);
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, '0');
  const dd = String(d.getDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

function formatPrettyDate(tsMs) {
  return new Date(tsMs).toLocaleDateString([], {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  });
}

function scoreStatusLabel(score) {
  if (score >= 75) return 'Aligned';
  if (score >= 55) return 'Mild Drift';
  return 'Slouching';
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

/**
 * Computes full-session statistics, breakdown, and plain-English ergonomic insights.
 */
export function buildExportSummary(state) {
  const timeline = Array.isArray(state.history) && state.history.length > 0
    ? state.history
    : Array.isArray(state.timeline)
      ? state.timeline
      : [];
  const episodes = Array.isArray(state.episodes) ? state.episodes : [];
  const nowMs = Date.now();

  const hasTimeline = timeline.length > 0;
  const startMs = hasTimeline ? timeline[0].ts : nowMs;
  const endMs = hasTimeline ? timeline[timeline.length - 1].ts : nowMs;

  let avgScore = 0;
  let alignedCount = 0;
  let driftCount = 0;
  let slouchCount = 0;

  if (hasTimeline) {
    let sum = 0;
    for (const pt of timeline) {
      sum += pt.score;
      if (pt.score >= 75) alignedCount += 1;
      else if (pt.score >= 55) driftCount += 1;
      else slouchCount += 1;
    }
    avgScore = Math.round(sum / timeline.length);
  } else if (state.scoreCount > 0) {
    avgScore = Math.round(state.scoreSum / state.scoreCount);
  } else if (state.liveScore !== null) {
    avgScore = Math.round(state.liveScore);
  }

  const totalSamples = timeline.length || state.activeSeconds || 0;
  const activeSeconds = Math.max(state.activeSeconds || 0, timeline.length);
  const alignedPct =
    totalSamples > 0
      ? Math.round(
          ((hasTimeline ? alignedCount : state.alignedSeconds || 0) / totalSamples) * 100
        )
      : 0;
  const driftPct = hasTimeline ? Math.round((driftCount / totalSamples) * 100) : 0;
  const slouchPct = hasTimeline ? Math.max(0, 100 - alignedPct - driftPct) : 0;

  const avgRecoverySec =
    state.recoverySamples && state.recoverySamples.length > 0
      ? Math.round(
          state.recoverySamples.reduce((a, b) => a + b, 0) / state.recoverySamples.length
        )
      : null;

  // Cause frequency breakdown from episodes
  const causeMap = new Map();
  for (const ep of episodes) {
    const key = (ep.cause || 'Slouch').trim();
    causeMap.set(key, (causeMap.get(key) || 0) + 1);
  }
  const causeBreakdown = Array.from(causeMap.entries())
    .sort((a, b) => b[1] - a[1])
    .map(([cause, count]) => ({ cause, count }));
  const topCause = causeBreakdown[0]?.cause || 'None — stayed aligned';

  const breathingRating =
    avgScore >= 78 ? 'Open' : avgScore >= 55 ? 'Mild Restriction' : 'Tight / Compressed';

  const gradeLabel =
    avgScore >= 85
      ? 'Strong Alignment'
      : avgScore >= 75
        ? 'Steady Posture'
        : avgScore >= 60
          ? 'Mild Drift'
          : 'Needs Reset';

  const gradeColor =
    avgScore >= 75 ? '#4ca893' : avgScore >= 55 ? '#e09a45' : '#e06a5a';

  // Build plain-English insight + recommendations
  let insightHeadline = 'Solid upright endurance across your session';
  let insightBody =
    'Your head stayed stacked over your shoulders for most of the session, keeping your diaphragm open for deeper breathing.';
  const recommendations = [];

  if (avgScore >= 85 && episodes.length <= 1) {
    insightHeadline = 'Strong alignment & open breathing space';
    insightBody = `You stayed aligned ${alignedPct}% of the time with minimal drift. Keep taking short movement breaks every 45–60 minutes to lock in this baseline.`;
  } else if (topCause.toLowerCase().includes('head') || topCause.toLowerCase().includes('neck')) {
    insightHeadline = 'Primary pattern: forward head drift';
    insightBody = `Most dips came from "${topCause}". Raising your display closer to eye level and nudging your chin gently back will relieve neck strain and open your airway.`;
  } else if (
    topCause.toLowerCase().includes('shoulder') ||
    topCause.toLowerCase().includes('chest') ||
    topCause.toLowerCase().includes('round')
  ) {
    insightHeadline = 'Primary pattern: shoulder & chest rounding';
    insightBody = `Rolling shoulders forward accounted for most alerts ("${topCause}"). Relaxing your elbows closer to your sides and lifting your sternum helps free your ribcage.`;
  } else if (avgScore >= 70) {
    insightHeadline = 'Good overall baseline with occasional drift';
    insightBody = `You maintained alignment ${alignedPct}% of the session${
      avgRecoverySec !== null ? ` and corrected slouch alerts in an average of ${avgRecoverySec}s` : ''
    }. Small ergonomic tweaks will push you past 85+.`;
  } else {
    insightHeadline = 'Frequent posture fatigue detected';
    insightBody = `Your average score was ${avgScore}/100 with ${slouchPct}% time slouching. Try raising your screen height, scooting your chair closer, and resetting every 25 minutes.`;
  }

  if (topCause.toLowerCase().includes('head') || topCause.toLowerCase().includes('neck')) {
    recommendations.push(
      'Screen height: Raise the top third of your monitor to eye level so your ears stay stacked over your shoulders.'
    );
  } else {
    recommendations.push(
      'Head stack: Keep ears softly aligned over your shoulders instead of craning toward the screen.'
    );
  }

  if (avgScore < 78) {
    recommendations.push(
      'Breathing space: Un-round your shoulders and lift your sternum slightly to give your diaphragm full room to expand.'
    );
  } else {
    recommendations.push(
      'Maintain momentum: Pair your strong seated alignment with a 2-minute stand-and-stretch break every 45–60 minutes.'
    );
  }

  if (avgRecoverySec !== null && avgRecoverySec <= 8) {
    recommendations.push(
      `Fast correction (${avgRecoverySec}s avg): Your awareness is sharp — you respond quickly to subtle drift cues.`
    );
  } else if (episodes.length > 0) {
    recommendations.push(
      'Earlier cueing: Consider lowering the Slouch Grace Period in Settings to catch forward drift before fatigue sets in.'
    );
  } else {
    recommendations.push(
      'Zero slouch episodes: Great endurance. Keep lighting steady and camera framed at chest-to-head level.'
    );
  }

  const showSec = endMs - startMs < 120000;
  const periodLabel =
    hasTimeline && endMs > startMs
      ? `${formatShortTime(startMs, showSec)} – ${formatShortTime(endMs, showSec)}`
      : `${formatShortTime(startMs, showSec)}`;

  return {
    hasData: hasTimeline || state.scoreCount > 0,
    timeline,
    episodes,
    startMs,
    endMs,
    showSec,
    dateStamp: formatDateStamp(endMs),
    dateLabel: formatPrettyDate(endMs),
    periodLabel,
    durationLabel: formatDurationHuman(activeSeconds),
    activeSeconds,
    alignedSeconds: hasTimeline ? alignedCount : state.alignedSeconds || 0,
    avgScore,
    alignedPct,
    driftPct,
    slouchPct,
    alertsTriggered: state.alertCount ?? state.alertsTriggered ?? 0,
    avgRecoverySec,
    topCause,
    causeBreakdown,
    breathingRating,
    gradeLabel,
    gradeColor,
    viewLabel: state.activeView === 'side' ? 'Side Profile' : 'Front Webcam',
    insightHeadline,
    insightBody,
    recommendations,
    toolUrl: TOOL_URL,
    toolUrlShort: TOOL_URL_SHORT,
  };
}

// --- Canvas Helpers ---
function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function wrapCanvasText(ctx, text, x, y, maxWidth, lineHeight, maxLines = 4) {
  const words = text.split(/\s+/);
  let line = '';
  let lineCount = 0;
  let curY = y;

  for (let i = 0; i < words.length; i++) {
    const testLine = line ? `${line} ${words[i]}` : words[i];
    if (ctx.measureText(testLine).width > maxWidth && line) {
      lineCount += 1;
      if (lineCount >= maxLines) {
        ctx.fillText(`${line.slice(0, -1)}…`, x, curY);
        return curY + lineHeight;
      }
      ctx.fillText(line, x, curY);
      line = words[i];
      curY += lineHeight;
    } else {
      line = testLine;
    }
  }
  if (line) {
    ctx.fillText(line, x, curY);
    curY += lineHeight;
  }
  return curY;
}

function downsampleTimeline(timeline, maxPts = 140) {
  if (timeline.length <= maxPts) return timeline;
  const step = timeline.length / maxPts;
  const out = [];
  for (let i = 0; i < maxPts; i++) {
    const start = Math.floor(i * step);
    const end = Math.max(start + 1, Math.floor((i + 1) * step));
    let sum = 0;
    for (let j = start; j < end && j < timeline.length; j++) sum += timeline[j].score;
    const mid = Math.min(timeline.length - 1, Math.floor((start + end) / 2));
    out.push({
      ts: timeline[mid].ts,
      score: Math.round(sum / (end - start)),
    });
  }
  return out;
}

// --- 1. Shareable Social Card (PNG, 1080x1350 4:5 Portrait) ---
export async function exportShareCardPng(state, showToast) {
  const s = buildExportSummary(state);
  if (!s.hasData) {
    showToast?.('Track a few seconds first so there is session data to export');
    return;
  }

  const W = 1080;
  const H = 1350;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');

  // Deep Calm Studio background gradient
  const bg = ctx.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, '#0d1916');
  bg.addColorStop(0.55, '#122621');
  bg.addColorStop(1, '#0b1412');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Subtle ambient sage glow behind score ring
  const glow = ctx.createRadialGradient(W * 0.5, 390, 20, W * 0.5, 390, 390);
  glow.addColorStop(0, 'rgba(76, 168, 147, 0.24)');
  glow.addColorStop(1, 'rgba(76, 168, 147, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, W, H);

  // Outer subtle frame
  drawRoundedRect(ctx, 36, 36, W - 72, H - 72, 40);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
  ctx.lineWidth = 2;
  ctx.stroke();

  const fontSans = "'General Sans', 'Satoshi', -apple-system, BlinkMacSystemFont, sans-serif";

  // Top Header: Brand + Date Pill
  ctx.fillStyle = '#4ca893';
  ctx.beginPath();
  ctx.arc(98, 108, 12, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#f2f7f5';
  ctx.font = `700 34px ${fontSans}`;
  ctx.textAlign = 'left';
  ctx.fillText('ALIGNED', 124, 119);

  ctx.fillStyle = 'rgba(220, 236, 230, 0.62)';
  ctx.font = `500 22px ${fontSans}`;
  ctx.fillText('POSTURE & BREATHING SUMMARY', 124, 152);

  // Date & Period pill on right
  const metaText = `${s.dateLabel}  ·  ${s.durationLabel}`;
  ctx.font = `600 23px ${fontSans}`;
  const pillW = Math.min(440, ctx.measureText(metaText).width + 48);
  drawRoundedRect(ctx, W - 84 - pillW, 84, pillW, 52, 26);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.07)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = '#e7f2ee';
  ctx.textAlign = 'center';
  ctx.fillText(metaText, W - 84 - pillW / 2, 118);

  // Time period subtitle on right
  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(220, 236, 230, 0.58)';
  ctx.font = `500 21px ${fontSans}`;
  ctx.fillText(`${s.periodLabel}  ·  ${s.viewLabel}`, W - 88, 166);

  // Hero Score Ring
  const cx = W / 2;
  const cy = 378;
  const radius = 148;

  // Ring track
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
  ctx.lineWidth = 24;
  ctx.stroke();

  // Ring progress arc
  const startAngle = -Math.PI / 2;
  const endAngle = startAngle + (Math.max(4, s.avgScore) / 100) * Math.PI * 2;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, startAngle, endAngle);
  ctx.strokeStyle = s.gradeColor;
  ctx.lineWidth = 24;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Score digits inside ring
  ctx.textAlign = 'center';
  ctx.fillStyle = '#ffffff';
  ctx.font = `700 104px ${fontSans}`;
  ctx.fillText(String(s.avgScore), cx, cy + 24);

  ctx.fillStyle = 'rgba(220, 236, 230, 0.62)';
  ctx.font = `600 19px ${fontSans}`;
  ctx.fillText('POSTURE SCORE / 100', cx, cy + 62);

  // Grade badge below ring
  const badgeText = s.gradeLabel.toUpperCase();
  ctx.font = `700 22px ${fontSans}`;
  const badgeW = ctx.measureText(badgeText).width + 54;
  drawRoundedRect(ctx, cx - badgeW / 2, cy + 172, badgeW, 46, 23);
  ctx.fillStyle = 'rgba(76, 168, 147, 0.16)';
  ctx.fill();
  ctx.strokeStyle = s.gradeColor;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = '#f2f7f5';
  ctx.fillText(badgeText, cx, cy + 203);

  // 3 KPI Stat Cards
  const cardY = 638;
  const cardH = 164;
  const gap = 24;
  const cardW = (W - 168 - gap * 2) / 3;
  const stats = [
    {
      label: 'ALIGNED TIME',
      value: `${s.alignedPct}%`,
      sub: `${formatDurationHuman(s.alignedSeconds)} upright`,
    },
    {
      label: 'BREATHING SPACE',
      value: s.breathingRating.split(' ')[0],
      sub: s.avgScore >= 78 ? 'Open diaphragm' : s.avgScore >= 55 ? 'Mild narrowing' : 'Compressed ribcage',
    },
    {
      label: 'SLOUCH ALERTS',
      value: String(s.alertsTriggered),
      sub: s.avgRecoverySec !== null ? `Avg recovery ${s.avgRecoverySec}s` : 'Zero slouch episodes',
    },
  ];

  stats.forEach((st, idx) => {
    const x = 84 + idx * (cardW + gap);
    drawRoundedRect(ctx, x, cardY, cardW, cardH, 24);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(220, 236, 230, 0.56)';
    ctx.font = `600 19px ${fontSans}`;
    ctx.fillText(st.label, x + 28, cardY + 42);

    ctx.fillStyle = '#ffffff';
    ctx.font = `700 46px ${fontSans}`;
    ctx.fillText(st.value, x + 28, cardY + 104);

    ctx.fillStyle = 'rgba(220, 236, 230, 0.64)';
    ctx.font = `500 20px ${fontSans}`;
    ctx.fillText(st.sub, x + 28, cardY + 140);
  });

  // Full-Session Timeline Sparkline Card
  const chartCardY = 830;
  const chartCardH = 204;
  drawRoundedRect(ctx, 84, chartCardY, W - 168, chartCardH, 24);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.045)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.09)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(220, 236, 230, 0.6)';
  ctx.font = `600 19px ${fontSans}`;
  ctx.fillText('FULL SESSION TIMELINE', 114, chartCardY + 38);

  ctx.textAlign = 'right';
  ctx.fillStyle = 'rgba(220, 236, 230, 0.5)';
  ctx.font = `500 18px ${fontSans}`;
  ctx.fillText(
    `${formatShortTime(s.startMs, s.showSec)}  →  ${formatShortTime(s.endMs, s.showSec)}`,
    W - 114,
    chartCardY + 38
  );

  const plotX = 114;
  const plotY = chartCardY + 58;
  const plotW = W - 228;
  const plotH = 116;

  // 75-score dashed reference line
  const refY = plotY + plotH * (1 - 0.75);
  ctx.save();
  ctx.setLineDash([7, 7]);
  ctx.strokeStyle = 'rgba(76, 168, 147, 0.35)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(plotX, refY);
  ctx.lineTo(plotX + plotW, refY);
  ctx.stroke();
  ctx.restore();

  const pts = downsampleTimeline(
    s.timeline.length >= 2
      ? s.timeline
      : [
          { ts: s.startMs, score: s.avgScore },
          { ts: s.endMs, score: s.avgScore },
        ],
    120
  );

  // Fill gradient under sparkline
  ctx.beginPath();
  pts.forEach((pt, i) => {
    const px = plotX + (i / Math.max(1, pts.length - 1)) * plotW;
    const py = plotY + plotH * (1 - Math.max(0, Math.min(100, pt.score)) / 100);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.lineTo(plotX + plotW, plotY + plotH);
  ctx.lineTo(plotX, plotY + plotH);
  ctx.closePath();
  const areaGrad = ctx.createLinearGradient(0, plotY, 0, plotY + plotH);
  areaGrad.addColorStop(0, 'rgba(76, 168, 147, 0.35)');
  areaGrad.addColorStop(1, 'rgba(76, 168, 147, 0.02)');
  ctx.fillStyle = areaGrad;
  ctx.fill();

  // Stroke sparkline
  ctx.beginPath();
  pts.forEach((pt, i) => {
    const px = plotX + (i / Math.max(1, pts.length - 1)) * plotW;
    const py = plotY + plotH * (1 - Math.max(0, Math.min(100, pt.score)) / 100);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = '#5cc2a9';
  ctx.lineWidth = 4;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // Personalized Analysis / Takeaway Card
  const insY = 1060;
  const insH = 148;
  drawRoundedRect(ctx, 84, insY, W - 168, insH, 22);
  ctx.fillStyle = 'rgba(76, 168, 147, 0.1)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(76, 168, 147, 0.24)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Accent bar
  drawRoundedRect(ctx, 106, insY + 24, 6, insH - 48, 3);
  ctx.fillStyle = '#4ca893';
  ctx.fill();

  ctx.textAlign = 'left';
  ctx.fillStyle = '#ffffff';
  ctx.font = `700 25px ${fontSans}`;
  ctx.fillText(s.insightHeadline, 132, insY + 50);

  ctx.fillStyle = 'rgba(230, 243, 238, 0.8)';
  ctx.font = `500 21px ${fontSans}`;
  wrapCanvasText(ctx, s.insightBody, 132, insY + 86, W - 246, 30, 2);

  // Footer with Tool Link
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(84, 1244);
  ctx.lineTo(W - 84, 1244);
  ctx.stroke();

  ctx.textAlign = 'left';
  ctx.fillStyle = 'rgba(220, 236, 230, 0.56)';
  ctx.font = `500 20px ${fontSans}`;
  ctx.fillText('Free · 100% On-Device Posture & Breathing Monitor', 84, 1284);

  ctx.textAlign = 'right';
  ctx.fillStyle = '#6ad1b8';
  ctx.font = `700 22px ${fontSans}`;
  ctx.fillText(s.toolUrlShort, W - 84, 1284);

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (!blob) {
    showToast?.('Could not generate share card image');
    return;
  }

  const filename = `aligned-posture-card-${s.dateStamp}.png`;
  const file = new File([blob], filename, { type: 'image/png' });

  // Prefer native Share Sheet on mobile browsers when supported
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({
        files: [file],
        title: `Aligned Posture Score: ${s.avgScore}/100`,
        text: `My posture score was ${s.avgScore}/100 (${s.alignedPct}% aligned over ${s.durationLabel}). Try it free on-device: ${s.toolUrl}`,
      });
      showToast?.('Share card ready');
      return;
    } catch (err) {
      if (err?.name === 'AbortError') return;
    }
  }

  triggerDownload(blob, filename);
  showToast?.('Share card PNG downloaded');
}

// --- High-DPI Light-Theme Chart Renderer for PDF ---
function renderPdfTimelineChart(s) {
  const W = 1400;
  const H = 380;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  const padL = 74;
  const padR = 32;
  const padT = 26;
  const padB = 54;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const font = "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";

  // Horizontal gridlines + Y labels
  [0, 50, 75, 100].forEach((val) => {
    const y = padT + plotH * (1 - val / 100);
    ctx.save();
    if (val === 75) {
      ctx.setLineDash([8, 6]);
      ctx.strokeStyle = 'rgba(35, 101, 86, 0.45)';
      ctx.lineWidth = 2;
    } else {
      ctx.strokeStyle = '#e5ece9';
      ctx.lineWidth = 1.5;
    }
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = val === 75 ? '#236556' : '#64746f';
    ctx.font = `${val === 75 ? '700' : '500'} 20px ${font}`;
    ctx.textAlign = 'right';
    ctx.fillText(String(val), padL - 14, y + 7);
  });

  const pts = downsampleTimeline(
    s.timeline.length >= 2
      ? s.timeline
      : [
          { ts: s.startMs, score: s.avgScore },
          { ts: s.endMs, score: s.avgScore },
        ],
    160
  );

  // Area fill
  ctx.beginPath();
  pts.forEach((pt, i) => {
    const x = padL + (i / Math.max(1, pts.length - 1)) * plotW;
    const y = padT + plotH * (1 - Math.max(0, Math.min(100, pt.score)) / 100);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.lineTo(padL, padT + plotH);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  grad.addColorStop(0, 'rgba(35, 101, 86, 0.22)');
  grad.addColorStop(1, 'rgba(35, 101, 86, 0.02)');
  ctx.fillStyle = grad;
  ctx.fill();

  // Score curve
  ctx.beginPath();
  pts.forEach((pt, i) => {
    const x = padL + (i / Math.max(1, pts.length - 1)) * plotW;
    const y = padT + plotH * (1 - Math.max(0, Math.min(100, pt.score)) / 100);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#236556';
  ctx.lineWidth = 4;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // X-axis labels (start, mid, end)
  ctx.fillStyle = '#64746f';
  ctx.font = `500 20px ${font}`;
  ctx.textAlign = 'left';
  ctx.fillText(formatShortTime(s.startMs, s.showSec), padL, H - 16);
  ctx.textAlign = 'center';
  ctx.fillText(
    formatShortTime(Math.round((s.startMs + s.endMs) / 2), s.showSec),
    padL + plotW / 2,
    H - 16
  );
  ctx.textAlign = 'right';
  ctx.fillText(formatShortTime(s.endMs, s.showSec), padL + plotW, H - 16);

  return canvas.toDataURL('image/png');
}

// --- 2. In-Depth 1-Page PDF Report ---
export async function exportReportPdf(state, showToast) {
  const s = buildExportSummary(state);
  if (!s.hasData) {
    showToast?.('Track a few seconds first so there is session data to export');
    return;
  }

  showToast?.('Building 1-page PDF report...');
  try {
    await loadExternalScript(JSPDF_CDN);
  } catch {
    showToast?.('Could not load PDF generator — check your internet connection');
    return;
  }

  const { jsPDF } = window.jspdf;
  const doc = new jsPDF({ unit: 'pt', format: 'letter', orientation: 'portrait' });
  const pageW = doc.internal.pageSize.getWidth(); // 612
  const pageH = doc.internal.pageSize.getHeight(); // 792
  const margin = 40;
  const contentW = pageW - margin * 2;

  // Top Header Banner
  doc.setFillColor(26, 67, 57);
  doc.rect(0, 0, pageW, 82, 'F');

  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(20);
  doc.text('ALIGNED', margin, 36);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(10.5);
  doc.setTextColor(208, 232, 224);
  doc.text('Posture & Breathing Session Report  ·  100% On-Device Analysis', margin, 56);

  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10.5);
  doc.text(`${s.dateLabel}  (${s.periodLabel})`, pageW - margin, 36, { align: 'right' });

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  doc.setTextColor(208, 232, 224);
  doc.text(`Active Duration: ${s.durationLabel}  ·  ${s.viewLabel}`, pageW - margin, 56, {
    align: 'right',
  });

  // Executive KPI Strip (4 cards)
  const kpiY = 102;
  const kpiH = 70;
  const kpiGap = 10;
  const kpiW = (contentW - kpiGap * 3) / 4;
  const kpis = [
    { label: 'AVG POSTURE SCORE', value: `${s.avgScore} / 100`, sub: s.gradeLabel },
    {
      label: 'ALIGNED TIME',
      value: `${s.alignedPct}%`,
      sub: `${formatDurationHuman(s.alignedSeconds)} upright`,
    },
    {
      label: 'SLOUCH ALERTS',
      value: String(s.alertsTriggered),
      sub: s.avgRecoverySec !== null ? `Avg recovery: ${s.avgRecoverySec}s` : 'No slouch episodes',
    },
    {
      label: 'BREATHING SPACE',
      value: s.breathingRating.split(' ')[0],
      sub: `${s.alignedPct}% ok · ${s.driftPct}% drift · ${s.slouchPct}% low`,
    },
  ];

  kpis.forEach((k, i) => {
    const x = margin + i * (kpiW + kpiGap);
    doc.setFillColor(246, 250, 248);
    doc.setDrawColor(218, 230, 225);
    doc.roundedRect(x, kpiY, kpiW, kpiH, 6, 6, 'FD');

    doc.setTextColor(96, 114, 108);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(7.5);
    doc.text(k.label, x + 10, kpiY + 18);

    doc.setTextColor(22, 42, 36);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(16);
    doc.text(k.value, x + 10, kpiY + 42);

    doc.setTextColor(88, 106, 100);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.text(k.sub, x + 10, kpiY + 58);
  });

  // Full Session Timeline Chart
  let y = 194;
  doc.setTextColor(22, 42, 36);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11.5);
  doc.text('Full Session Posture Timeline', margin, y);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(96, 114, 108);
  doc.text('Dashed line = 75-point aligned threshold', pageW - margin, y, { align: 'right' });

  y += 8;
  const chartUrl = renderPdfTimelineChart(s);
  const chartH = 148;
  doc.setDrawColor(222, 232, 228);
  doc.roundedRect(margin, y, contentW, chartH, 6, 6, 'S');
  doc.addImage(chartUrl, 'PNG', margin + 4, y + 4, contentW - 8, chartH - 8);

  // Two-column Deep Dive
  y += chartH + 24;
  const colGap = 18;
  const leftW = contentW * 0.52;
  const rightW = contentW - leftW - colGap;
  const rightX = margin + leftW + colGap;

  // Left Column: Ergonomic & Breathing Analysis
  doc.setTextColor(22, 42, 36);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11.5);
  doc.text('Ergonomic & Breathing Analysis', margin, y);

  let ly = y + 14;
  doc.setFillColor(240, 248, 244);
  doc.setDrawColor(196, 224, 214);
  const bodyLines = doc.splitTextToSize(s.insightBody, leftW - 22);
  const insightBoxH = 34 + bodyLines.length * 12;
  doc.roundedRect(margin, ly, leftW, insightBoxH, 6, 6, 'FD');

  doc.setTextColor(26, 67, 57);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text(s.insightHeadline, margin + 11, ly + 18);

  doc.setTextColor(50, 68, 62);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9);
  doc.text(bodyLines, margin + 11, ly + 33);

  ly += insightBoxH + 16;
  doc.setTextColor(22, 42, 36);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text('Posture Distribution & Top Trigger', margin, ly);

  ly += 14;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9);
  doc.setTextColor(56, 74, 68);
  doc.text(
    `Aligned (75+): ${s.alignedPct}%   ·   Mild Drift (55–74): ${s.driftPct}%   ·   Slouch (<55): ${s.slouchPct}%`,
    margin,
    ly
  );
  ly += 14;
  doc.text(`Top Posture Cue: ${s.topCause}`, margin, ly);

  ly += 20;
  doc.setTextColor(22, 42, 36);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text('Actionable Recommendations', margin, ly);

  ly += 14;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.8);
  doc.setTextColor(52, 70, 64);
  s.recommendations.forEach((rec) => {
    const lines = doc.splitTextToSize(`• ${rec}`, leftW - 4);
    doc.text(lines, margin + 2, ly);
    ly += lines.length * 11.5 + 6;
  });

  // Right Column: Slouch Episodes Table
  doc.setTextColor(22, 42, 36);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11.5);
  doc.text('Slouch Episodes Log', rightX, y);

  let ry = y + 14;
  // Table header
  doc.setFillColor(238, 244, 241);
  doc.rect(rightX, ry, rightW, 20, 'F');
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(66, 84, 78);
  doc.text('TIME', rightX + 6, ry + 13);
  doc.text('PRIMARY CUE', rightX + 58, ry + 13);
  doc.text('LOW', rightX + rightW - 56, ry + 13, { align: 'right' });
  doc.text('DUR', rightX + rightW - 8, ry + 13, { align: 'right' });
  ry += 20;

  if (s.episodes.length === 0) {
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9);
    doc.setTextColor(88, 106, 100);
    doc.text('Zero slouch episodes recorded in this session.', rightX + 6, ry + 20);
  } else {
    const shown = s.episodes.slice(0, 11);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.2);
    shown.forEach((ep, idx) => {
      if (idx % 2 === 1) {
        doc.setFillColor(249, 252, 250);
        doc.rect(rightX, ry, rightW, 19, 'F');
      }
      doc.setTextColor(40, 56, 51);
      doc.text(String(ep.time || ''), rightX + 6, ry + 13);
      const causeStr = String(ep.cause || 'Slouch');
      doc.text(causeStr.length > 22 ? `${causeStr.slice(0, 21)}…` : causeStr, rightX + 58, ry + 13);
      doc.text(String(ep.minScore ?? ''), rightX + rightW - 56, ry + 13, { align: 'right' });
      doc.text(`${ep.durationSec ?? 0}s`, rightX + rightW - 8, ry + 13, { align: 'right' });
      ry += 19;
    });
    if (s.episodes.length > shown.length) {
      doc.setTextColor(96, 114, 108);
      doc.setFontSize(8);
      doc.text(
        `+ ${s.episodes.length - shown.length} additional episodes (see Excel export for full list)`,
        rightX + 6,
        ry + 14
      );
    }
  }

  // Footer
  doc.setDrawColor(220, 230, 226);
  doc.line(margin, pageH - 46, pageW - margin, pageH - 46);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(100, 118, 112);
  doc.text('Generated locally in your browser · Zero video or telemetry uploaded', margin, pageH - 28);

  doc.setTextColor(35, 101, 86);
  doc.setFont('helvetica', 'bold');
  doc.textWithLink(s.toolUrl, pageW - margin, pageH - 28, {
    url: s.toolUrl,
    align: 'right',
  });

  doc.save(`aligned-posture-report-${s.dateStamp}.pdf`);
  showToast?.('1-page PDF report downloaded');
}

// --- 3. Excel Workbook (.xlsx) ---
export async function exportSessionExcel(state, showToast) {
  const s = buildExportSummary(state);
  if (!s.hasData) {
    showToast?.('Track a few seconds first so there is session data to export');
    return;
  }

  showToast?.('Building Excel workbook...');
  try {
    await loadExternalScript(XLSX_CDN);
  } catch {
    showToast?.('Could not load Excel generator — check your internet connection');
    return;
  }

  const XLSX = window.XLSX;
  const wb = XLSX.utils.book_new();

  // Sheet 1: Summary
  const summaryRows = [
    ['Aligned — Posture & Breathing Session Summary', ''],
    ['Date', s.dateLabel],
    ['Time Period', s.periodLabel],
    ['Active Duration', s.durationLabel],
    ['Active Seconds', s.activeSeconds],
    ['Camera Mode', s.viewLabel],
    ['', ''],
    ['Average Posture Score (0-100)', s.avgScore],
    ['Posture Grade', s.gradeLabel],
    ['Aligned Time (%)', `${s.alignedPct}%`],
    ['Mild Drift Time (%)', `${s.driftPct}%`],
    ['Slouching Time (%)', `${s.slouchPct}%`],
    ['Breathing Space Rating', s.breathingRating],
    ['Slouch Alerts Triggered', s.alertsTriggered],
    ['Slouch Episodes Logged', s.episodes.length],
    ['Average Recovery Time (sec)', s.avgRecoverySec !== null ? s.avgRecoverySec : 'N/A'],
    ['Top Posture Cue', s.topCause],
    ['', ''],
    ['Key Takeaway', s.insightHeadline],
    ['Analysis', s.insightBody],
    ['Tool Link', s.toolUrl],
  ];
  const wsSummary = XLSX.utils.aoa_to_sheet(summaryRows);
  wsSummary['!cols'] = [{ wch: 34 }, { wch: 64 }];
  XLSX.utils.book_append_sheet(wb, wsSummary, 'Summary');

  // Sheet 2: Full Timeline
  const timelineRows = [
    ['Timestamp (ISO)', 'Clock Time', 'Posture Score', 'Status'],
    ...s.timeline.map((pt) => [
      new Date(pt.ts).toISOString(),
      new Date(pt.ts).toLocaleTimeString(),
      pt.score,
      scoreStatusLabel(pt.score),
    ]),
  ];
  const wsTimeline = XLSX.utils.aoa_to_sheet(timelineRows);
  wsTimeline['!cols'] = [{ wch: 26 }, { wch: 14 }, { wch: 15 }, { wch: 14 }];
  XLSX.utils.book_append_sheet(wb, wsTimeline, 'Timeline');

  // Sheet 3: Slouch Episodes
  const episodeRows = [
    ['Time', 'Primary Cue', 'Lowest Score', 'Duration (sec)'],
    ...s.episodes.map((ep) => [ep.time, ep.cause, ep.minScore, ep.durationSec]),
  ];
  const wsEpisodes = XLSX.utils.aoa_to_sheet(episodeRows);
  wsEpisodes['!cols'] = [{ wch: 14 }, { wch: 32 }, { wch: 14 }, { wch: 16 }];
  XLSX.utils.book_append_sheet(wb, wsEpisodes, 'Slouch Episodes');

  XLSX.writeFile(wb, `aligned-posture-data-${s.dateStamp}.xlsx`);
  showToast?.('Excel workbook (.xlsx) downloaded');
}
