// The photo pipeline of pawmatch/detect.py and pawmatch/embed.py, in plain JavaScript.
// No DOM and no model runtime here, so the page, the parity run, and the tests share it.
// Images are {data: Uint8 RGB, w, h}.

const SIZE = 224;
const BITS = 2 ** 22; // Pillow's fixed-point precision for 8-bit images

export function rgbaToRgb(rgba, w, h) {
  const data = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; j < data.length; i += 4, j += 3) {
    data[j] = rgba[i]; data[j + 1] = rgba[i + 1]; data[j + 2] = rgba[i + 2];
  }
  return { data, w, h };
}

function bicubic(x) {
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

// Pillow's precompute_coeffs: for each output pixel, the first input pixel and its integer weights.
function coefficients(from, to) {
  const scale = from / to, stretch = Math.max(scale, 1), support = 2 * stretch, out = [];
  for (let i = 0; i < to; i++) {
    const center = (i + 0.5) * scale;
    const lo = Math.max(Math.trunc(center - support + 0.5), 0);
    const hi = Math.min(Math.trunc(center + support + 0.5), from);
    const k = [];
    let sum = 0;
    for (let x = lo; x < hi; x++) {
      const v = bicubic((x - center + 0.5) / stretch);
      k.push(v);
      sum += v;
    }
    out.push([lo, k.map((v) => Math.trunc((v / sum) * BITS + (v / sum < 0 ? -0.5 : 0.5)))]);
  }
  return out;
}

const clip = (sum) => Math.min(255, Math.max(0, Math.floor((sum + BITS / 2) / BITS)));

// Image.resize(BICUBIC). A browser canvas resizes differently, which would change the embedding.
export function resize({ data, w, h }, tw, th) {
  let src = data;
  if (w !== tw) {
    const out = new Uint8Array(tw * h * 3), ks = coefficients(w, tw);
    for (let y = 0; y < h; y++) for (let x = 0; x < tw; x++) {
      const [lo, k] = ks[x];
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let i = 0, p = (y * w + lo) * 3 + c; i < k.length; i++, p += 3) s += src[p] * k[i];
        out[(y * tw + x) * 3 + c] = clip(s);
      }
    }
    src = out;
  }
  if (h !== th) {
    const out = new Uint8Array(tw * th * 3), ks = coefficients(h, th), row = tw * 3;
    for (let y = 0; y < th; y++) {
      const [lo, k] = ks[y];
      for (let x = 0; x < row; x++) {
        let s = 0;
        for (let i = 0, p = lo * row + x; i < k.length; i++, p += row) s += src[p] * k[i];
        out[y * row + x] = clip(s);
      }
    }
    src = out;
  }
  return { data: src, w: tw, h: th };
}

export function crop({ data, w }, x0, y0, x1, y1) {
  const cw = x1 - x0, ch = y1 - y0, out = new Uint8Array(cw * ch * 3);
  for (let y = 0; y < ch; y++) {
    const start = ((y0 + y) * w + x0) * 3;
    out.set(data.subarray(start, start + cw * 3), y * cw * 3);
  }
  return { data: out, w: cw, h: ch };
}

// Python's round(): halves go to the even neighbor.
const round = (v) => (Math.abs(v % 1) === 0.5 ? 2 * Math.round(v / 2) : Math.round(v));

// detect.align: the square around the box, moved to lie inside the photo.
export function square([x0, y0, x1, y1], w, h, scale) {
  const side = Math.min(scale * Math.max(x1 - x0, y1 - y0), w, h);
  const left = Math.min(Math.max((x0 + x1 - side) / 2, 0), w - side);
  const top = Math.min(Math.max((y0 + y1 - side) / 2, 0), h - side);
  return [round(left), round(top), round(left + side), round(top + side)];
}

// detect.crop_route
export function cropRoute(box, w, h, cover) {
  if (!box) return "whole_photo_no_box";
  const [x0, y0, x1, y1] = box;
  const covered = (Math.max(0, Math.min(x1, w) - Math.max(x0, 0)) * Math.max(0, Math.min(y1, h) - Math.max(y0, 0))) / (w * h);
  return covered > cover ? "whole_photo_box_covers_most" : "face_box";
}

// CHW float32: (value / 255 - mean) / std
export function toTensor({ data, w, h }, mean = [0, 0, 0], std = [1, 1, 1]) {
  const n = w * h, out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) out[c * n + i] = (data[i * 3 + c] / 255 - mean[c]) / std[c];
  return out;
}

export function topMatches(embedding, gallery, k) {
  const d = embedding.length, scores = [];
  for (let i = 0; i < gallery.length / d; i++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += embedding[j] * gallery[i * d + j];
    scores.push([i, s]);
  }
  return scores.sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, k).map(([index, score]) => ({ index, score }));
}

// The whole path. drawn is a box from the visitor, used in place of the detector's.
// run(name, tensor, dims) runs one model and resolves to its outputs by name. A drawn box
// never touches the detector, so matching works without one.
export async function match(img, drawn, cfg, gallery, run) {
  const { w, h } = img;
  let box = drawn, score = null;
  if (!drawn) {
    const { boxes, scores } = await run("detector", toTensor(img), [3, h, w]);
    let best = -1;
    for (let i = 0; i < scores.length; i++) if (scores[i] > cfg.detector.threshold && (best < 0 || scores[i] > scores[best])) best = i;
    box = best < 0 ? null : Array.from(boxes.slice(best * 4, best * 4 + 4));
    score = best < 0 ? null : scores[best];
  }
  const route = drawn ? "drawn_box" : cropRoute(box, w, h, cfg.detector.cover);
  const area = route.startsWith("whole") ? [0, 0, w, h] : square(box, w, h, cfg.detector.crop_scale);
  const face = resize(crop(img, ...area), SIZE, SIZE);
  const { mean, std } = cfg.embedding_model;
  const { embedding } = await run("embedding", toTensor(face, mean, std), [1, 3, SIZE, SIZE]);
  return { route, box, score, area, embedding, matches: topMatches(embedding, gallery, cfg.top_k) };
}
