"""Browser demo (demo/): model export, parity run, and asset check.

Fixed before the parity run (decisions.md, 2026-12-24):
- Embedding model: the ArcFace fine-tune of the DogFaceNet study, first final seed.
- Weights are stored as fp16 and expanded to fp32 when the model loads.
- Gallery: one photo per dog of the locked test split, through the service path
  (detect, crop, embed). It is only a gallery: no accuracy is measured on it here.
- Confidence threshold: detect.confidence_threshold on val_a impostor scores.
- Samples: the first query photo of three test dogs and the first photo of one val_b
  dog, which is not in the gallery, drawn with seed SEED. Not picked for their results.
- Parity: photos from validation only, through a real browser and through Python.

demo/assets/ is not tracked by git. It is published as a GitHub Release file, and
demo/manifest.json holds the size and SHA-256 of every file in it.

Usage: python -m pawmatch.demo export ORT_WEB_DIST | serve | parity [BROWSER_BINARY] | verify | pack
"""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path

DEMO, ASSETS, MANIFEST = Path("demo"), Path("demo/assets"), Path("demo/manifest.json")
PARITY_OUT, PARITY_DIR = Path("results/demo_parity.json"), Path("data/cache/demo_parity")
STUDY = Path("results/dogfacenet_study.json")
CONFIG, MODEL, ARM, STUDY_SEED = "configs/dogfacenet_train.toml", "dinov2_vits14", "arcface", 1
RELEASE, GALLERY_FAR, TOP_K, SEED = "demo-v1", 0.1, 5, 0
ORT_FILES = ("ort.wasm.bundle.min.mjs", "ort-wasm-simd-threaded.wasm")
LICENSES = {"apache-2.0.txt": "timm", "torchvision.txt": "torchvision"}  # license texts, from the installed packages
DOWNLOAD = ("detector_fp16.onnx", "embedding_fp16.onnx", "ort-wasm-simd-threaded.wasm", "gallery.f32")
N_DOGFACENET, N_OXFORD, N_LARGE, LARGE_SIDE = 200, 100, 20, 4032
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def describe(path):
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def verify(root=ASSETS, manifest=MANIFEST):
    """Problems with the files under root: missing, extra, or changed since the export."""
    files = json.loads(Path(manifest).read_text())["files"]
    found = {p.relative_to(root).as_posix(): p for p in Path(root).rglob("*") if p.is_file()}
    return ([f"missing: {n}" for n in files if n not in found] + [f"not in the manifest: {n}" for n in found if n not in files]
            + [f"changed: {n}" for n in files if n in found and describe(found[n]) != files[n]])


def study_run():
    """The study run the demo uses, and its committed test result next to the mean over seeds."""
    r = json.loads(STUDY.read_text())
    c, rank1 = r["settings"], r["models"][ARM]["rank1"]
    return {"run": f"{ARM}_lr{c['lr_backbone']:g}_seed{STUDY_SEED}_stop{c['steps']}",
            "rank1": rank1["per_seed"][r["seeds"].index(STUDY_SEED)], "rank1_mean": rank1["value"],
            "seeds": len(r["seeds"]), "queries": r["n"]["rank1"]["values"], "dogs": r["n"]["rank1"]["dogs"],
            "source": STUDY.as_posix(), "split_sha256": r["split_sha256"]}


def half_weights(path):
    """Stores large float weights as fp16, each expanded by a Cast when the model loads.
    All arithmetic stays fp32, so no fp16 support is needed in the browser."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(path)
    weights, casts = [], []
    for t in m.graph.initializer:
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32 and a.size >= 1024:
            weights.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_fp16"))
            casts.append(helper.make_node("Cast", [t.name + "_fp16"], [t.name], to=TensorProto.FLOAT))
        else:
            weights.append(t)
    nodes = casts + list(m.graph.node)
    del m.graph.initializer[:], m.graph.node[:]
    m.graph.initializer.extend(weights)
    m.graph.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def export_models(path):
    """Writes the detector and the embedding model of a detect.ServicePath as ONNX."""
    import timm
    import torch
    from torchvision.models.detection import transform
    from torchvision.models.detection._utils import BoxCoder

    def resize(image, min_size, max_size, target=None, fixed_size=None):
        # torchvision's export computes the scale in fp32, which often gives 799 px where
        # PyTorch gives 800. This is PyTorch's arithmetic in double precision. The tensors
        # have one element each because the exporter turns zero-dimensional ones into fp32.
        double = partial(torch.tensor, dtype=torch.float64)
        shape = torch._shape_as_tensor(image).to(torch.float64)
        h, w = shape[1:2], shape[2:3]
        scale = torch.minimum(double([min_size]) / torch.minimum(h, w), double([max_size]) / torch.maximum(h, w))
        size = [torch.floor(v * scale).to(torch.int64)[0] for v in (h, w)]
        return torch.nn.functional.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0], target

    def decode(self, rel_codes, boxes):
        # torchvision's version reshapes to (number of boxes, -1), which ONNX Runtime
        # rejects when a photo gives no box at all, such as a blank one.
        return self.decode_single(rel_codes, torch.cat(boxes)).reshape(-1, rel_codes.shape[1] // 4, 4)

    class Normalized(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return torch.nn.functional.normalize(self.model(x), dim=1)

    save = partial(torch.onnx.export, dynamo=False, opset_version=17, input_names=["image"])
    timm.layers.set_fused_attn(False)
    save(Normalized(path.model).cpu().eval(), torch.randn(1, 3, 224, 224), ASSETS / "embedding_fp16.onnx", output_names=["embedding"])
    photo, originals = torch.rand(3, 375, 500), (BoxCoder.decode, transform._resize_image_and_masks)
    BoxCoder.decode, transform._resize_image_and_masks = decode, resize
    try:
        save(path.detector.model.cpu().eval(), ([photo],), ASSETS / "detector_fp16.onnx", output_names=["boxes", "labels", "scores"],
             dynamic_axes={"image": {1: "h", 2: "w"}, "boxes": {0: "n"}, "labels": {0: "n"}, "scores": {0: "n"}})
    finally:
        BoxCoder.decode, transform._resize_image_and_masks = originals
    for name in ("embedding_fp16.onnx", "detector_fp16.onnx"):
        half_weights(ASSETS / name)


def load():
    """Config with a [serve] section for the demo model, its splits, and the Python service path."""
    from pawmatch import data, detect

    cfg = data.load_config(CONFIG)
    cfg["serve"] = {"model": MODEL, "checkpoint": str(cfg["cache_dir"] / "study" / f"{study_run()['run']}.pt"),
                    "confident_gallery_far": GALLERY_FAR, "top_k": TOP_K}
    splits, sha = data.load_splits(cfg)
    if sha != study_run()["split_sha256"]:
        sys.exit("the split is not the one the study used")
    return cfg, splits, detect.service_path(cfg)


def samples(splits, gallery):
    """[(photo path, dog, in the gallery)] by the fixed rule in the module docstring."""
    from pawmatch import data

    out, rng = [], random.Random(SEED)
    for split, n in (("test", 3), ("val_b", 1)):
        items = splits[split]
        photos = {d: [i for i in ix if split != "test" or i not in gallery] for d, ix in data.by_dog(items).items()}
        for d in rng.sample([d for d in photos if photos[d]], n):
            out.append((items[photos[d][0]][0], d, split == "test"))
    return out


def export(ort_dist):
    import shutil

    import numpy as np
    import torch

    from pawmatch import data, detect, evaluate

    commit = evaluate.commit(("pawmatch",))
    cfg, splits, path = load()
    checkpoint = torch.load(cfg["serve"]["checkpoint"], map_location="cpu")
    if cfg["dataset"]["name"] != "dogfacenet" or checkpoint["terms"] is not None:
        sys.exit("only a model trained on DogFaceNet may be published (DATA.md)")
    shutil.rmtree(ASSETS, ignore_errors=True)
    (ASSETS / "gallery").mkdir(parents=True)
    (ASSETS / "samples").mkdir()

    emb, dogs, impostors, calibration = detect.service_index(cfg, path)
    test = splits["test"]
    g, _, _ = data.gallery_query(test, cfg["protocol"]["seed"])
    assert [test[i][1] for i in g] == list(dogs)
    threshold, _, _ = detect.confidence_threshold(impostors, GALLERY_FAR, len(emb))
    val_b = path.items(splits["val_b"], range(len(splits["val_b"])))[0]
    emb.astype("<f4").tofile(ASSETS / "gallery.f32")
    for i in g:
        shutil.copyfile(test[i][0], ASSETS / "gallery" / f"{test[i][1]}.jpg")
    chosen = []
    for n, (photo, dog, known) in enumerate(samples(splits, set(g)), 1):
        shutil.copyfile(photo, ASSETS / "samples" / f"{n}.jpg")
        chosen.append({"file": f"samples/{n}.jpg", "dog": dog, "in_gallery": known})
    for name in ORT_FILES:
        shutil.copyfile(Path(ort_dist) / name, ASSETS / name)
    shutil.copyfile("NOTICE", ASSETS / "NOTICE.txt")
    (ASSETS / "licenses").mkdir()
    for name, package in LICENSES.items():
        text = next(f for f in metadata.files(package) if f.name == "LICENSE").locate()
        shutil.copyfile(text, ASSETS / "licenses" / name)
    shutil.copyfile(Path(ort_dist).parent / "LICENSE", ASSETS / "licenses" / "onnxruntime.txt")
    mean, std = path.model.pretrained_cfg["mean"], path.model.pretrained_cfg["std"]
    export_models(path)

    MANIFEST.write_text(json.dumps({
        "release": RELEASE, "code_commit": commit, "top_k": TOP_K, "download": list(DOWNLOAD),
        "embedding_model": {"architecture": MODEL, "trained_on": "dogfacenet", "split": cfg["dataset"]["split"],
                            "weights": "fp16, computed in fp32", "mean": mean, "std": std, "result": study_run()},
        "detector": {"trained_on": "oxford_pets", "license": "CC BY-SA 4.0", "weights": "fp16, computed in fp32",
                     "threshold": detect.THRESHOLD, "crop_scale": detect.CROP_SCALE, "cover": detect.COVER},
        "gallery": {"dataset": "dogfacenet", "split": "test", "license": "CC BY 4.0", "dogs": list(map(str, dogs))},
        "confidence": {"threshold": threshold, "target_gallery_far": GALLERY_FAR, "calibrated_on": "val_a impostor pairs",
                       "impostor_pairs": calibration["n_val_a_impostor_pairs"], "val_b_photos": len(val_b),
                       "achieved_gallery_far_val_b": float(((val_b @ emb.T).max(1) >= threshold).mean())},
        "samples": chosen,
        "files": {p.relative_to(ASSETS).as_posix(): describe(p) for p in sorted(ASSETS.rglob("*")) if p.is_file()},
    }, indent=1) + "\n")
    print(MANIFEST, f"{sum(json.loads(MANIFEST.read_text())['files'][n]['bytes'] for n in DOWNLOAD) / 1e6:.1f} MB first download")


class Handler(SimpleHTTPRequestHandler):
    """demo/ as the site root, plus the parity page, its photos, and a POST for its results."""
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".js": "text/javascript",
                      ".wasm": "application/wasm"}
    results = None

    def translate_path(self, path):
        clean = path.split("?")[0]
        if clean == "/parity.html":
            return "scripts/demo_parity.html"
        if clean.startswith("/parity/"):
            return str(PARITY_DIR / Path(clean).name)
        return super().translate_path(path)

    def do_POST(self):
        Handler.results = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


@contextmanager
def server(port=0):
    s = ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(DEMO)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        yield f"http://localhost:{s.server_port}"
    finally:
        s.shutdown()


def parity_photos(splits, seed):
    """[(set, photo path, dog or None)], validation only. DogFaceNet photos are already
    224 px, so the Oxford ones (internal validation of the detector) test the resizing,
    and the last set tests EXIF rotation and the size limit."""
    from PIL import Image

    from pawmatch import data, headdet

    val = splits["val_a"] + splits["val_b"]
    g, q, _ = data.gallery_query(val, seed)
    out = [("dogfacenet", *val[i]) for i in random.Random(SEED).sample(q, N_DOGFACENET)]
    dogs, _, held = headdet.half_a_split()
    picked = random.Random(SEED).sample(held, N_OXFORD)
    out += [("oxford", dogs[i][0], None) for i in picked]
    PARITY_DIR.mkdir(parents=True, exist_ok=True)
    for i in picked[:N_LARGE]:
        with Image.open(dogs[i][0]) as im:
            big = im.convert("RGB")
        scale = LARGE_SIDE / max(big.size)
        big = big.resize([round(v * scale) for v in big.size], Image.BICUBIC).transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[0x0112] = 6  # stored sideways, shown upright, as phones do
        target = PARITY_DIR / f"large_{Path(dogs[i][0]).stem}.jpg"
        big.save(target, quality=92, exif=exif)
        out.append(("large_sideways", str(target), None))
    return out, [val[i] for i in g]


def python_side(path, paths):
    """Embedding, crop route, and detector box per photo, with EXIF rotation applied first."""
    import numpy as np
    from PIL import Image, ImageOps

    from pawmatch import detect

    out = {"embedding": [], "route": [], "box": []}  # boxes as shares of the width and height
    for p in paths:
        with Image.open(p) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        found = path.detector([img])[0]
        face, route = detect.face_crop(img, found)
        out["embedding"].append(detect.embed_faces(path.model, path.tf, [face])[0])
        out["route"].append(route)
        out["box"].append(found and [v / s for v, s in zip(found[0], img.size * 2)])
    return {**out, "embedding": np.array(out["embedding"])}


def compare(photos, py, js, gallery, gallery_dogs):
    """Per photo set: how closely the browser's embeddings, routes, boxes, and top matches follow Python's."""
    import numpy as np

    from pawmatch import detect

    out, js_emb = {}, np.array([r["embedding"] for r in js], np.float32)
    top_py, top_js = (py["embedding"] @ gallery.T).argmax(1), (js_emb @ gallery.T).argmax(1)
    cosine = (py["embedding"] * js_emb).sum(1)
    for name in dict.fromkeys(s for s, _, _ in photos):
        ix = np.array([i for i, p in enumerate(photos) if p[0] == name])
        both = [i for i in ix if py["box"][i] and js[i]["box"]]
        r = {"photos": len(ix), "cosine_mean": float(cosine[ix].mean()), "cosine_min": float(cosine[ix].min()),
             "same_top_match": float((top_py[ix] == top_js[ix]).mean()), "same_top_match_count": int((top_py[ix] == top_js[ix]).sum()),
             "same_crop_route": float(np.mean([py["route"][i] == js[i]["route"] for i in ix])),
             "box_iou_mean": float(np.mean([detect.iou(py["box"][i], js[i]["box"]) for i in both])),
             "box_iou_min": float(min(detect.iou(py["box"][i], js[i]["box"]) for i in both))}
        if photos[ix[0]][2] is not None:
            true = np.array([photos[i][2] for i in ix])
            r["validation_rank1"] = {"python": float((gallery_dogs[top_py[ix]] == true).mean()),
                                     "browser": float((gallery_dogs[top_js[ix]] == true).mean())}
        out[name] = r
    return out


def parity(browser=CHROME):
    """Runs every parity photo through Python and through the page's own code in a browser."""
    import numpy as np

    from pawmatch import evaluate

    commit = evaluate.commit(("pawmatch", "demo", "scripts"))
    if problems := verify():
        sys.exit("\n".join(problems))
    cfg, splits, path = load()
    photos, gallery_items = parity_photos(splits, cfg["protocol"]["seed"])
    for old in PARITY_DIR.glob("photo_*"):
        old.unlink()
    for i, (_, p, _) in enumerate(photos):
        (PARITY_DIR / f"photo_{i}").symlink_to(Path(p).resolve())
    Handler.results = None
    with server() as url, tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        page = f"{url}/parity.html?n={len(photos)}"
        flags = (["--headless", "--profile", profile, page] if "firefox" in browser.lower() else
                 ["--headless=new", f"--user-data-dir={profile}", "--no-first-run", page])
        # Safari has no headless mode, so its run opens a window.
        process = subprocess.Popen(["open", "-a", "Safari", page] if browser == "safari" else [browser, *flags],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            # Nothing is timed, so the Python side runs while the browser works.
            gallery = path.items(gallery_items, range(len(gallery_items)))[0]
            py = python_side(path, [p for _, p, _ in photos])
            deadline = time.time() + 900
            while Handler.results is None and time.time() < deadline:
                time.sleep(0.5)
        finally:
            process.terminate()
            process.wait()
    js = Handler.results
    if js is None or "error" in js:
        sys.exit(f"the browser run failed: {js}")
    sets = compare(photos, py, js["photos"], gallery, np.array([d for _, d in gallery_items]))
    result = {"what": "the demo page's own code in a browser against the Python service path, same model",
              "photos": "validation only: DogFaceNet val_a and val_b queries, and the Oxford photos held out from detector training",
              "large_sideways": f"{N_LARGE} of the Oxford photos enlarged to {LARGE_SIDE} px and stored sideways with an EXIF tag",
              "gallery": f"one photo per DogFaceNet validation dog ({len(gallery)}), embedded in Python for both sides",
              "browser": js["browser"], "hardware": evaluate.hardware(), "code_commit": commit,
              "manifest_sha256": describe(MANIFEST)["sha256"], "sets": sets}
    print(json.dumps(result, indent=1))
    return result


def main(job, *args):
    if job == "export":
        export(*args)
    elif job == "verify":
        sys.exit("\n".join(verify()) or None)
    elif job == "pack":
        if problems := verify():
            sys.exit("\n".join(problems))
        subprocess.run(["tar", "-czf", "demo-assets.tar.gz", "-C", str(ASSETS), "."], check=True)
        print("demo-assets.tar.gz")
    elif job == "serve":
        with server(int(args[0]) if args else 8080) as url:
            print(url, flush=True)
            threading.Event().wait()
    elif job == "parity":
        result = parity(*args)
        if not args:  # other browsers are printed only
            PARITY_OUT.write_text(json.dumps(result, indent=1) + "\n")
            print(PARITY_OUT)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
