// Runs both models away from the page's main thread. It receives the files the page has
// already downloaded and makes no request of its own.
import * as ort from "./assets/ort.wasm.bundle.min.mjs";
import { match, rgbaToRgb } from "./pipeline.js";

let cfg, gallery;
const sessions = {};

async function run(name, data, dims) {
  const input = new ort.Tensor("float32", data, dims);
  const out = await sessions[name].run({ image: input });
  return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, t.data]));
}

async function load({ config, files }) {
  cfg = config;
  gallery = new Float32Array(files["gallery.f32"]);
  ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers that threads need
  ort.env.wasm.wasmBinary = files["ort-wasm-simd-threaded.wasm"];
  const options = { executionProviders: ["wasm"] };
  sessions.embedding = await ort.InferenceSession.create(new Uint8Array(files["embedding_fp16.onnx"]), options);
  try {
    sessions.detector = await ort.InferenceSession.create(new Uint8Array(files["detector_fp16.onnx"]), options);
  } catch {
    // Without a detector the page asks the visitor to draw the box.
  }
}

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") {
      await load(msg);
      self.postMessage({ type: "ready", detector: Boolean(sessions.detector) });
    } else {
      const img = rgbaToRgb(msg.rgba, msg.w, msg.h);
      self.postMessage({ type: "result", id: msg.id, ...(await match(img, msg.box, cfg, gallery, run)) });
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, message: String(e?.message || e) });
  }
};
