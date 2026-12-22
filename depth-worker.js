/* depth-worker.js — Optional 100% local monocular depth estimation via Depth Anything V2 Small */

let depthPipeline = null;
let loading = false;

self.onmessage = async (event) => {
  const { type, imageData, width, height, points } = event.data || {};

  if (type === 'init') {
    if (depthPipeline || loading) return;
    loading = true;
    try {
      self.postMessage({ type: 'status', status: 'loading', message: 'Loading local Depth Anything V2 Small (~25–50 MB)...' });
      const { pipeline, env } = await import(
        'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1/dist/transformers.min.js'
      );
      env.allowLocalModels = false;

      // Prefer WebGPU when available; fall back gracefully to WASM
      const hasWebGPU = typeof navigator !== 'undefined' && 'gpu' in navigator;
      const device = hasWebGPU ? 'webgpu' : 'wasm';
      const dtype = hasWebGPU ? 'fp16' : 'q8';

      depthPipeline = await pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', {
        device,
        dtype,
        progress_callback: (p) => {
          if (p && typeof p.progress === 'number') {
            self.postMessage({
              type: 'progress',
              progress: Math.round(p.progress),
              message: `Downloading local depth model (${Math.round(p.progress)}%)...`,
            });
          }
        },
      });

      self.postMessage({
        type: 'status',
        status: 'ready',
        device,
        message: `Local depth active (${device.toUpperCase()})`,
      });
    } catch (err) {
      self.postMessage({
        type: 'status',
        status: 'error',
        message: 'Local depth unavailable on this browser — using 3D pose landmarks',
        error: String(err),
      });
    } finally {
      loading = false;
    }
    return;
  }

  if (type === 'estimate' && depthPipeline && imageData && points) {
    try {
      const { RawImage } = await import(
        'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1/dist/transformers.min.js'
      );
      const raw = new RawImage(new Uint8ClampedArray(imageData), width, height, 4).rgb();
      const out = await depthPipeline(raw);
      const tensor = out.predicted_depth;
      const data = tensor.data;
      const [h, w] = tensor.dims.slice(-2);

      // Sample a 7x7 neighborhood so one noisy pixel cannot swing the gap.
      const sampleAt = (nx, ny) => {
        const cx = Math.max(3, Math.min(w - 4, Math.round(nx * (w - 1))));
        const cy = Math.max(3, Math.min(h - 4, Math.round(ny * (h - 1))));
        let sum = 0;
        let count = 0;
        for (let dy = -3; dy <= 3; dy++) {
          for (let dx = -3; dx <= 3; dx++) {
            sum += data[(cy + dy) * w + (cx + dx)];
            count++;
          }
        }
        return sum / count;
      };

      // Robust 10th–90th percentile span so a bright background pixel cannot
      // rescale the whole face-vs-shoulder gap.
      const sampled = [];
      for (let i = 0; i < data.length; i += 8) sampled.push(data[i]);
      sampled.sort((a, b) => a - b);
      const minVal = sampled[Math.floor(sampled.length * 0.1)] ?? sampled[0];
      const maxVal = sampled[Math.floor(sampled.length * 0.9)] ?? sampled[sampled.length - 1];
      const span = Math.max(1e-4, maxVal - minVal);

      const faceD = (sampleAt(points.nose.x, points.nose.y) - minVal) / span;
      const lShD = (sampleAt(points.lSh.x, points.lSh.y) - minVal) / span;
      const rShD = (sampleAt(points.rSh.x, points.rSh.y) - minVal) / span;
      const shD = (lShD + rShD) / 2;

      // Positive gap = face is closer to camera than shoulders (Depth Anything V2 outputs inverse depth: larger = closer)
      const depthGap = faceD - shD;

      self.postMessage({
        type: 'depthResult',
        faceDepth: faceD,
        shoulderDepth: shD,
        depthGap,
      });
    } catch {
      self.postMessage({ type: 'depthSkip' });
    }
  }
};
