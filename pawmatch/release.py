"""The /match service from the published release: `make serve`.

The release (demo/manifest.json) holds the fine-tuned matching model, the face
detector, the gallery, and the confidence threshold that the browser demo uses. This
module runs the same files with ONNX Runtime, so the service needs no dataset, no
checkpoint, and no PyTorch, and it cannot drift from the demo.

The path is detect.py's: detect, crop, embed. `python -m pawmatch.release check`
embeds every gallery photo again and compares the result with the published gallery,
which PyTorch made on another machine. It measures agreement, never accuracy.

Usage: python -m pawmatch.release fetch | check
"""
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from pawmatch import demo, detect

URL = "https://github.com/Bosc01/pawmatch/releases/download/{}/demo-assets.tar.gz"
CHECK_OUT = Path("results/service_check.json")
# The detector shrinks every photo to at most 1333 px itself. Larger photos are shrunk
# to this first, or a 48-megapixel one would need over half a gigabyte.
DETECT_SIDE = 2048


def manifest():
    return json.loads(demo.MANIFEST.read_text())


def fetch(root=demo.ASSETS, url=None):
    """Puts the release files in root, unless they are there. Every size and hash must match."""
    root = Path(root)
    if root.exists():
        if problems := demo.verify(root):  # perhaps a new export: never overwrite it
            sys.exit(f"{root} does not match demo/manifest.json. Move it away to download the release.\n" + "\n".join(problems))
        return root
    url = url or URL.format(manifest()["release"])
    size = sum(f["bytes"] for f in manifest()["files"].values())
    print(f"Downloading the models and the gallery ({size / 1e6:.0f} MB unpacked) from {url}", flush=True)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        archive, files = Path(tmp) / "assets.tar.gz", Path(tmp) / "assets"
        with urllib.request.urlopen(url, timeout=60) as r, archive.open("wb") as f:
            shutil.copyfileobj(r, f)
        with tarfile.open(archive) as t:
            t.extractall(files, filter="data")
        if problems := demo.verify(files):
            sys.exit("The download does not match demo/manifest.json:\n" + "\n".join(problems))
        files.rename(root)  # last, so an interrupted download leaves nothing behind
    return root


class Models:
    """The detector and the embedding model, with the interfaces serve.Matcher expects."""

    def __init__(self, root, config):
        import onnxruntime

        def session(name):
            return onnxruntime.InferenceSession(str(root / name), providers=["CPUExecutionProvider"])

        self.detector, self.embedding = session("detector_fp16.onnx"), session("embedding_fp16.onnx")
        self.threshold = config["detector"]["threshold"]
        self.mean, self.std = (np.array(config["embedding_model"][k], np.float32) for k in ("mean", "std"))

    @staticmethod
    def pixels(img):
        return np.asarray(img, np.float32) / 255

    def detect_faces(self, images):
        """The best head box in the photo's own pixels, and its score, or None."""
        out = []
        for img in images:
            shrink = min(1, DETECT_SIDE / max(img.size))
            small = img if shrink == 1 else img.resize([round(v * shrink) for v in img.size], Image.BICUBIC)
            boxes, scores = self.detector.run(["boxes", "scores"], {"image": self.pixels(small).transpose(2, 0, 1)})
            if not (scores > self.threshold).any():
                out.append(None)
                continue
            best = int(scores.argmax())
            to_photo = np.tile(np.divide(img.size, small.size), 2)
            out.append((tuple(float(v) for v in boxes[best] * to_photo), float(scores[best])))
        return out

    def embed_face(self, face):
        x = (self.pixels(face.resize((224, 224), Image.BICUBIC)) - self.mean) / self.std
        return self.embedding.run(["embedding"], {"image": x.transpose(2, 0, 1)[None]})[0][0]


def matcher(root=demo.ASSETS):
    from pawmatch import serve

    m = manifest()
    models, dogs, limit = Models(Path(root), m), np.array(m["gallery"]["dogs"]), m["confidence"]
    gallery = np.fromfile(Path(root) / "gallery.f32", "<f4").reshape(len(dogs), -1)
    return serve.Matcher(models.detect_faces, models.embed_face, gallery, dogs, None, limit["target_gallery_far"],
                         m["top_k"], threshold=limit["threshold"])


def about_model():
    """What GET /about says about the matching model."""
    e = manifest()["embedding_model"]
    r = e["result"]
    return {"architecture": e["architecture"], "fine_tuned_on": e["trained_on"], "release": manifest()["release"],
            "test_rank1": r["rank1"], "test_rank1_mean_of_runs": r["rank1_mean"], "runs": r["seeds"],
            "test_photos": r["queries"], "test_dogs": r["dogs"], "source": r["source"]}


def check(root=demo.ASSETS):
    """Every gallery photo through this service, against the published embedding of the same photo."""
    from pawmatch import evaluate

    m, commit = matcher(root), evaluate.commit(("pawmatch",))
    cosine, own = [], 0
    for i, dog in enumerate(m.dogs):
        with Image.open(Path(root) / "gallery" / f"{dog}.jpg") as im:
            img = im.convert("RGB")
        crop, _ = detect.face_crop(img, m.detect_faces([img])[0])
        scores = m.gallery @ (e := m.embed_face(crop))
        cosine.append(float(e @ m.gallery[i]))
        own += int(scores.argmax()) == i
    samples = []
    for s in manifest()["samples"]:
        with Image.open(Path(root) / s["file"]) as im:
            r = m(im.convert("RGB"))
        samples.append({**s, "top_match": r["matches"][0]["dog_id"], "score": r["matches"][0]["score"],
                        "confidence": r["confidence"]})
    return {"what": "the service in ONNX Runtime against the published gallery embeddings, which PyTorch made from the same "
                    "photos. Agreement between two runs of one model, not accuracy.",
            "release": manifest()["release"], "photos": len(cosine), "cosine_min": min(cosine),
            "cosine_median": float(np.median(cosine)), "photos_above_0.99": sum(c > 0.99 for c in cosine), "own_photo_is_top_match": own, "confidence_threshold": m.threshold,
            "samples": samples, "hardware": evaluate.hardware(), "code_commit": commit}


def main(job):
    if job not in ("fetch", "check"):
        sys.exit(__doc__)
    root = fetch()
    if job == "check":
        result = check(root)
        CHECK_OUT.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:] or [""]))
