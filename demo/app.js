import { readPhoto } from "./photo.js";

const $ = (id) => document.getElementById(id);
const MODELS = { required: ["embedding_fp16.onnx", "ort-wasm-simd-threaded.wasm", "gallery.f32"], detector: "detector_fp16.onnx" };
const mb = (bytes) => `${Math.round(bytes / 1e6)} MB`;
const percent = (v) => `${(100 * v).toFixed(2)}%`;

let config, worker, detector = false, photo = null, box = null, job = 0;

function say(text, error = false) {
  $("message").textContent = text;
  $("message").hidden = !text;
  $("message").classList.toggle("error", error);
}

// A tiny module that uses one SIMD instruction, which ONNX Runtime Web needs.
const SIMD = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
const supported = () => typeof WebAssembly === "object" && WebAssembly.validate(SIMD) && "createImageBitmap" in window && "Worker" in window;

// ---- Model files: fetched once, then read from the browser's cache. ----

const url = (name) => `assets/${name}?v=${config.files[name].sha256.slice(0, 12)}`; // a changed file gets a new address
const openCache = () => ("caches" in window ? caches.open("pawmatch-models").catch(() => null) : Promise.resolve(null));

async function fetchFile(cache, name, onBytes) {
  const size = config.files[name].bytes, saved = await cache?.match(url(name));
  if (saved) {
    onBytes(size);
    return saved.arrayBuffer();
  }
  const response = await fetch(url(name));
  if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
  const data = new Uint8Array(size), reader = response.body.getReader();
  let at = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > size) throw new Error(`${name}: wrong size`);
    data.set(value, at);
    at += value.length;
    onBytes(value.length);
  }
  if (at !== size) throw new Error(`${name}: incomplete download`);
  // A full disk or private window can refuse this. The page still works, without the saving.
  await cache?.put(url(name), new Response(data)).catch(() => {});
  return data.buffer;
}

async function start() {
  $("download").hidden = true;
  $("loading").hidden = false;
  say("");
  try {
    const cache = await openCache(), total = config.download.reduce((s, n) => s + config.files[n].bytes, 0);
    let got = 0;
    const onBytes = (n) => {
      got += n;
      $("progress").value = got / total;
      $("progress-label").textContent = `Downloading: ${mb(got)} of ${mb(total)}`;
    };
    for (const old of (await cache?.keys()) ?? []) { // drop files from earlier versions
      if (!config.download.some((n) => old.url.endsWith(url(n)))) await cache.delete(old);
    }
    const files = {};
    for (const name of MODELS.required) files[name] = await fetchFile(cache, name, onBytes);
    // The detector is optional: without it, the visitor draws the box.
    files[MODELS.detector] = await fetchFile(cache, MODELS.detector, onBytes).catch(() => new ArrayBuffer(0));
    $("progress-label").textContent = "Starting the models";
    $("progress").removeAttribute("value");
    worker = new Worker("worker.js", { type: "module" });
    ({ detector } = await ask({ type: "load", config, files }, Object.values(files)));
  } catch (e) {
    console.error(e);
    worker?.terminate();
    $("loading").hidden = true;
    $("download").hidden = false;
    $("download").textContent = "Try again";
    say("The models could not be loaded. Check the connection and try again. If it keeps failing, this browser may not have enough memory.", true);
    return;
  }
  $("start").hidden = true;
  $("choose").hidden = false;
  $("choose-title").focus();
  if (!detector) say("The face detector could not be loaded. You can still match a photo: draw a box around the dog's face.");
}

function ask(msg, transfer = []) {
  return new Promise((resolve, reject) => {
    worker.onerror = (e) => reject(new Error(e.message || "worker failed"));
    worker.onmessage = ({ data }) => (data.type === "error" ? reject(new Error(data.message)) : resolve(data));
    worker.postMessage(msg, transfer);
  });
}

// ---- Choosing and matching a photo ----

const ROUTES = {
  face_box: "The box shows the face the detector found.",
  drawn_box: "Matched the box you drew.",
  whole_photo_no_box: "No dog face was found, so the whole photo was matched. If there is a dog, draw a box around its face.",
  whole_photo_box_covers_most: "The dog's face fills most of the photo, so the whole photo was matched.",
};

async function choose(blob) {
  const mine = ++job;
  say("Reading the photo.");
  try {
    const read = await readPhoto(blob);
    if (mine !== job) return;
    photo = read;
  } catch (e) {
    console.error(e);
    if (mine !== job) return;
    $("result").hidden = true;
    say("This file could not be read as an image. Try a JPEG or PNG photo.", true);
    return;
  }
  box = null;
  $("photo").width = photo.w;
  $("photo").height = photo.h;
  $("photo").setAttribute("aria-label", "The photo you chose");
  $("result").hidden = false;
  clearResult();
  draw();
  if (detector) {
    await match(null);
  } else {
    box = centered();
    draw();
    $("rematch").disabled = false;
    $("route").textContent = "Drag a box around the dog's face, then press the button.";
    say("");
    $("result-title").focus();
  }
}

function clearResult() {
  $("matches").replaceChildren();
  for (const id of ["verdict", "route", "score-note"]) $(id).textContent = "";
}

async function match(drawn) {
  const mine = ++job;
  say("Looking for the closest dogs. This can take several seconds.");
  busy(true);
  try {
    const r = await ask({ type: "match", rgba: photo.rgba, w: photo.w, h: photo.h, box: drawn });
    if (mine !== job) return;
    show(r);
    say("");
    $("result-title").focus();
  } catch (e) {
    console.error(e);
    if (mine === job) say("Matching failed on this device. Try a smaller photo, or reload the page.", true);
  } finally {
    busy(false);
  }
}

function busy(on) {
  $("file").disabled = on;
  $("rematch").disabled = on || !box;
  for (const b of $("samples").querySelectorAll("button")) b.disabled = on;
}

function show(r) {
  box = r.route.startsWith("whole") ? null : r.box;
  draw();
  const { threshold, val_b_photos: unknown, achieved_gallery_far_val_b: wrong } = config.confidence, sure = r.matches[0].score >= threshold;
  $("route").textContent = ROUTES[r.route];
  $("verdict").textContent = sure ? "Confident match: the first dog below." : "No confident match. These are the closest dogs, but this dog is probably not in the gallery.";
  $("matches").replaceChildren(...r.matches.map(({ index, score }, i) => {
    const li = document.createElement("li"), img = new Image(), p = document.createElement("p");
    const dog = config.gallery.dogs[index];
    img.src = `assets/gallery/${dog}.jpg`;
    img.alt = `Gallery photo of dog ${dog}`;
    p.className = "score";
    p.textContent = `${i + 1}. Dog ${dog}, score ${score.toFixed(2)}`;
    li.append(img, p);
    return li;
  }));
  $("score-note").textContent = `The score is the similarity of the two faces, at most 1. A first match at or above ${threshold.toFixed(2)} counts as confident. That limit was set on research photos, not on real found-dog photos. In a test on ${unknown} photos of dogs that are not in the gallery, ${(100 * wrong).toFixed(1)}% were still marked confident.`;
}

// ---- The box on the photo: drag, or arrow keys. In photo pixels. ----

const centered = () => {
  const side = Math.min(photo.w, photo.h) / 2;
  return [(photo.w - side) / 2, (photo.h - side) / 2, (photo.w + side) / 2, (photo.h + side) / 2];
};

function draw() {
  const canvas = $("photo"), g = canvas.getContext("2d");
  g.drawImage(photo.canvas, 0, 0);
  if (!box) return;
  const width = Math.max(2, canvas.width / 150);
  for (const [color, w] of [["#000", width * 2], ["#fff", width]]) {
    g.strokeStyle = color;
    g.lineWidth = w;
    g.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
  }
}

function setBox(b) {
  box = b;
  $("rematch").disabled = false;
  draw();
}

function watchCanvas() {
  const canvas = $("photo");
  let from = null, before = null;
  const at = (e) => {
    const r = canvas.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1) * canvas.width, Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1) * canvas.height];
  };
  canvas.addEventListener("pointerdown", (e) => {
    if ($("file").disabled) return; // a match is running
    canvas.setPointerCapture(e.pointerId);
    from = at(e);
    before = box;
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!from) return;
    const [x, y] = at(e);
    setBox([Math.min(x, from[0]), Math.min(y, from[1]), Math.max(x, from[0]), Math.max(y, from[1])]);
  });
  const end = () => {
    // A tap or a sliver is not a box.
    if (from && box && box !== before && Math.min(box[2] - box[0], box[3] - box[1]) < Math.min(photo.w, photo.h) / 50) {
      box = before;
      $("rematch").disabled = !box;
      draw();
    }
    from = null;
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("keydown", (e) => {
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!move || $("file").disabled) return;
    e.preventDefault();
    const step = Math.min(photo.w, photo.h) / 40, [dx, dy] = move.map((v) => v * step);
    let [x0, y0, x1, y1] = box ?? centered();
    if (e.shiftKey) {
      x1 = Math.min(Math.max(x1 + dx, x0 + step), photo.w);
      y1 = Math.min(Math.max(y1 + dy, y0 + step), photo.h);
    } else {
      const mx = Math.min(Math.max(dx, -x0), photo.w - x1), my = Math.min(Math.max(dy, -y0), photo.h - y1);
      [x0, y0, x1, y1] = [x0 + mx, y0 + my, x1 + mx, y1 + my];
    }
    setBox([x0, y0, x1, y1]);
  });
}

// ---- Page setup ----

function addSamples() {
  $("samples").replaceChildren(...config.samples.map((s, i) => {
    const li = document.createElement("li"), button = document.createElement("button"), img = new Image();
    img.src = `assets/${s.file}`;
    img.alt = "";
    button.type = "button";
    button.append(img, `Sample ${i + 1}: ${s.in_gallery ? "in the gallery" : "not in the gallery"}`);
    button.addEventListener("click", async () => {
      try {
        const response = await fetch(img.src);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        await choose(await response.blob());
      } catch (e) {
        console.error(e);
        say("The sample photo could not be loaded.", true);
      }
    });
    li.append(button);
    return li;
  }));
}

async function setup() {
  if (!supported()) {
    $("start-text").textContent = "";
    say("This browser cannot run the demo. Try a current version of Chrome, Safari, or Firefox.", true);
    return;
  }
  const response = await fetch("manifest.json");
  if (!response.ok) throw new Error(`manifest.json: HTTP ${response.status}`);
  config = await response.json();
  const r = config.embedding_model.result;
  $("accuracy").textContent = `On ${r.queries.toLocaleString("en-US")} test photos of ${r.dogs} dogs it had never seen, this matching model put the right dog first ${percent(r.rank1)} of the time. It is one of ${r.seeds} training runs, and their mean is ${percent(r.rank1_mean)}.`;
  addSamples();
  watchCanvas();
  $("file").addEventListener("change", () => $("file").files[0] && choose($("file").files[0]));
  $("rematch").addEventListener("click", () => match(box));
  $("download").addEventListener("click", start);
  const cache = await openCache();
  const missing = [];
  for (const n of config.download) if (!(await cache?.match(url(n)))) missing.push(config.files[n].bytes);
  if (!missing.length) {
    $("start-text").textContent = "The models are already saved on this device.";
    await start();
  } else {
    const size = mb(missing.reduce((a, b) => a + b, 0));
    $("start-text").textContent = `The demo needs a one-time download of ${size}. On a phone, use Wi-Fi if you can. Nothing downloads until you press the button, and the files are saved for your next visit.`;
    $("download").textContent = `Download the models (${size})`;
    $("download").hidden = false;
  }
}

setup().catch((e) => {
  console.error(e);
  $("start-text").textContent = "";
  say("The demo could not start. Reload the page to try again.", true);
});
