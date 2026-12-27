"""The service from the published release: download checks, and the committed agreement result.
Tests that run the models need onnxruntime and the release files, and skip without them."""
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
from pawmatch import demo, release  # noqa: E402

M = release.manifest()


@pytest.fixture
def published(tmp_path, monkeypatch):
    """A two-file release at a file:// address, with a manifest that matches it."""
    src = tmp_path / "src"
    (src / "gallery").mkdir(parents=True)
    (src / "gallery" / "1.jpg").write_bytes(b"photo")
    (src / "model.onnx").write_bytes(b"model")
    manifest, archive = tmp_path / "manifest.json", tmp_path / "a.tar.gz"
    files = {p.relative_to(src).as_posix(): demo.describe(p) for p in src.rglob("*") if p.is_file()}
    manifest.write_text(json.dumps({"release": "test", "files": files}))
    verify = demo.verify
    monkeypatch.setattr(demo, "MANIFEST", manifest)
    monkeypatch.setattr(demo, "verify", lambda root: verify(root, manifest))

    def pack():
        with tarfile.open(archive, "w:gz") as t:
            for p in src.iterdir():
                t.add(p, p.name)
        return archive.as_uri()

    return src, pack


def test_fetch_downloads_once_and_checks_every_file(tmp_path, published):
    root = tmp_path / "out" / "assets"
    assert release.fetch(root, published[1]()) == root
    assert (root / "gallery" / "1.jpg").read_bytes() == b"photo"
    release.fetch(root, "file:///nothing-here")  # already there: no download
    assert [p.name for p in root.parent.iterdir()] == ["assets"]


def test_a_changed_download_is_refused_and_leaves_nothing(tmp_path, published):
    src, pack = published
    (src / "model.onnx").write_bytes(b"other")
    with pytest.raises(SystemExit, match="changed: model.onnx"):
        release.fetch(tmp_path / "out" / "assets", pack())
    assert not list((tmp_path / "out").iterdir())


def test_fetch_never_overwrites_a_local_export(tmp_path, published):
    root = tmp_path / "assets"
    root.mkdir()
    (root / "model.onnx").write_bytes(b"new export")
    with pytest.raises(SystemExit, match="Move it away"):
        release.fetch(root, published[1]())
    assert (root / "model.onnx").read_bytes() == b"new export"


def test_service_check_is_for_the_published_release():
    r = json.loads(release.CHECK_OUT.read_text())
    assert (r["release"], r["photos"]) == (M["release"], len(M["gallery"]["dogs"]))
    assert r["confidence_threshold"] == M["confidence"]["threshold"]
    assert r["own_photo_is_top_match"] == r["photos"] and "not accuracy" in r["what"]
    assert [s["file"] for s in r["samples"]] == [s["file"] for s in M["samples"]]
    assert "uncommitted" not in r["code_commit"]


def test_about_shows_the_committed_study_result():
    run, about = demo.study_run(), release.about_model()
    assert (about["test_rank1"], about["test_rank1_mean_of_runs"]) == (run["rank1"], run["rank1_mean"])


def test_serve_requirements_are_pinned_like_the_full_ones():
    full = Path("requirements.txt").read_text().split()
    assert set(Path("requirements-serve.txt").read_text().split()) <= set(full)


def test_published_models_match_the_samples_even_when_a_photo_is_stored_sideways(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("httpx2")
    if not demo.ASSETS.exists():
        pytest.skip("no release files; run make serve once")
    from fastapi.testclient import TestClient

    from pawmatch import serve
    client = TestClient(serve.build_release_app())
    known, unknown = M["samples"][0], M["samples"][-1]
    body = client.post("/match", files={"photo": (demo.ASSETS / known["file"]).read_bytes()}).json()
    assert body["matches"][0]["dog_id"] == known["dog"] and body["confidence"] == "confident_match"
    assert body["operating_point"]["gallery_size"] == len(M["gallery"]["dogs"])
    assert client.get(body["matches"][0]["image_url"]).status_code == 200
    body = client.post("/match", files={"photo": (demo.ASSETS / unknown["file"]).read_bytes()}).json()
    assert not unknown["in_gallery"] and body["confidence"] == "uncertain"

    exif, side = Image.Exif(), tmp_path / "side.png"
    exif[0x0112] = 6  # the viewer must turn it 90 degrees clockwise
    with Image.open(demo.ASSETS / known["file"]) as im:
        im.convert("RGB").transpose(Image.Transpose.ROTATE_90).save(side, exif=exif)
    turned = client.post("/match", files={"photo": side.read_bytes()}).json()["matches"][0]
    upright = client.post("/match", files={"photo": (demo.ASSETS / known["file"]).read_bytes()}).json()["matches"][0]
    assert turned["dog_id"] == known["dog"] and turned["score"] == pytest.approx(upright["score"], abs=1e-5)


def test_the_detector_box_is_in_the_pixels_of_the_original_photo():
    """Large photos are shrunk before detection; the box must come back in full-size pixels."""
    class Session:
        def run(self, names, inputs):
            h, w = inputs["image"].shape[1:]
            assert max(h, w) == release.DETECT_SIDE
            return np.array([[0, 0, w / 2, h], [0, 0, w, h]], np.float32), np.array([0.9, 0.3], np.float32)

    models = object.__new__(release.Models)
    models.detector, models.threshold = Session(), 0.2
    (box, score), = models.detect_faces([Image.new("RGB", (4096, 2048))])
    assert box == pytest.approx((0, 0, 2048, 2048)) and score == pytest.approx(0.9)
    models.threshold = 0.95
    assert models.detect_faces([Image.new("RGB", (4096, 2048))]) == [None]
