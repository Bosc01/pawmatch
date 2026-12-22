"""The training study on synthetic dogs with a tiny model: resuming, selection, the locked
test set, and the statistics."""
import json
from pathlib import Path

import numpy as np
import pytest

from pawmatch import data, evaluate, study


def _grid(maps):
    return [{"arm": arm, "lr_backbone": lr, "validation": {str(s): {"map": m, "rank1": 0} for s, m in v.items()}}
            for (arm, lr), v in maps.items()]


def test_both_arms_share_the_settings_with_the_best_mean_validation_map():
    grid = _grid({("arcface", 1e-5): {200: 0.50, 400: 0.60}, ("arcface_bh", 1e-5): {200: 0.60, 400: 0.60},
                  ("arcface", 3e-5): {200: 0.90, 400: 0.10}, ("arcface_bh", 3e-5): {200: 0.20, 400: 0.10}})
    c = study.choose(grid)  # 0.90 alone does not win: its mean over the arms is 0.55
    assert (c["lr_backbone"], c["steps"]) == (1e-5, 400) and c["validation_map_mean_over_arms"] == pytest.approx(0.6)


def test_a_tie_goes_to_fewer_steps_then_the_lower_rate():
    grid = _grid({(a, lr): {200: 0.5, 400: 0.5} for a in study.ARMS for lr in (3e-5, 1e-5)})
    c = study.choose(grid)
    assert (c["lr_backbone"], c["steps"]) == (1e-5, 200)


def _units(hit, dogs):
    return {k: (hit, dogs) for k in study.METRICS}


def test_summary_reports_wins_losses_and_null_results():
    dogs = np.repeat(np.arange(60), 3)
    frozen, better = np.zeros(180, bool), np.ones(180, bool)
    frozen[::2] = True
    models, tests = study.summarize({"frozen": [_units(frozen, dogs)], "arcface": [_units(better, dogs)] * 3,
                                     "arcface_bh": [_units(frozen, dogs)] * 3}, 50, 0)
    assert len(tests) == 15 and models["arcface"]["rank1"]["per_seed"] == [1.0] * 3
    by = {(t["a"], t["b"]): t for t in tests if t["metric"] == "rank1"}
    assert by["arcface", "frozen"]["significant_at_0.05"] and not by["arcface_bh", "frozen"]["significant_at_0.05"]
    assert by["arcface_bh", "arcface"]["difference"] == -0.5
    line = study.headline(models, tests)
    assert "arcface 100.00% (above frozen)" in line and "arcface_bh 50.00% (no significant change from frozen)" in line


def test_per_unit_agrees_with_the_milestone_1_metrics():
    rng = np.random.default_rng(0)
    items = [(f"{d}/{k}.jpg", str(d)) for d in range(40) for k in range(4)]
    centre = np.repeat(rng.normal(size=(40, 16)), 4, 0)
    emb = centre + 1.2 * rng.normal(size=centre.shape)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    u, far = study.per_unit(items, emb, 0.5, 0, 0.5)
    m1, _ = evaluate.compute(items, emb, data.verification_pairs(items, 0), 0, 0.5, 10)
    assert u["rank1"][0].mean() == m1["closed_set"]["rank1"]["value"]
    assert u["rank5"][0].mean() == m1["closed_set"]["rank5"]["value"]
    assert u["map_leave_one_out"][0].mean() == m1["map_leave_one_out"]["value"]
    assert u["open_set_rank1"][0].mean() == m1["open_set"]["rank1_known"]["value"]
    assert 0 < far < 1


def test_the_real_split_is_disjoint_and_merges_duplicate_dogs():
    dogs = json.loads(Path("splits/dogfacenet_v2.json").read_text())["dogs"]
    everyone = [d for s in data.SPLITS for d in dogs[s]]
    assert len(everyone) == len(set(everyone))
    for keep, *others in json.loads(Path("splits/dogfacenet_aliases.json").read_text())["same_dog"]:
        assert keep in everyone and not set(others) & set(everyone)


def test_aliases_merge_two_folders_into_one_dog(tmp_path, monkeypatch):
    for d in range(20):
        (tmp_path / "imgs" / str(d)).mkdir(parents=True)
        for k in range(2):
            (tmp_path / "imgs" / str(d) / f"{d}.{k}.jpg").touch()
    (tmp_path / "aliases.json").write_text(json.dumps({"same_dog": [["3", "17"]]}))
    monkeypatch.setattr(data, "FROZEN_DIR", tmp_path / "splits")
    cfg = {"dataset": {"name": "dogfacenet", "split": "v2", "images": str(tmp_path / "imgs"), "seed": 0,
                       "aliases": str(tmp_path / "aliases.json"), "fractions": [0.65, 0.15]}}
    splits, _ = data.load_splits(cfg, freeze=True)
    count = {d: len(ix) for s in data.SPLITS for d, ix in data.by_dog(splits[s]).items()}
    assert count["3"] == 4 and "17" not in count and len(count) == 19
    assert (tmp_path / "splits" / "v2.json").exists()


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """100 synthetic dogs, four photos each, a tiny network, and a study config, in a temporary folder."""
    torch = pytest.importorskip("torch")
    from PIL import Image
    from torchvision import transforms as T

    from pawmatch import embed

    rng = np.random.default_rng(0)
    for d in range(100):
        (tmp_path / "imgs" / str(d)).mkdir(parents=True)
        colour = rng.integers(0, 255, 3)
        for k in range(4):
            px = np.clip(colour + rng.normal(0, 40, (8, 8, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(px).save(tmp_path / "imgs" / str(d) / f"{d}.{k}.jpg")

    class Net(torch.nn.Module):
        num_features = 8

        def __init__(self):
            super().__init__()
            torch.manual_seed(7)
            self.f = torch.nn.Linear(192, 8)

        def forward(self, x):
            return self.f(x.flatten(1))

    def build(_name, checkpoint=None):
        net = Net()
        if checkpoint:
            net.load_state_dict(torch.load(checkpoint)["backbone"])
        return net, T.Compose([T.Resize((8, 8)), T.ToTensor()])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(embed, "build", build)
    monkeypatch.setattr(embed, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(evaluate, "commit", lambda *a: "test")
    (tmp_path / "cfg.toml").write_text("""
[dataset]
name = "dogfacenet"
split = "tiny"
images = "imgs"
fractions = [0.65, 0.15]
seed = 0
[protocol]
seed = 0
unknown_frac = 0.5
bootstrap = 20
[study]
precision = "fp32"
max_steps = 6
eval_every = 3
checkpoint_every = 2
lr_backbone = [1e-3, 1e-2]
tune_seed = 0
final_seeds = [1, 2]
far = 0.05
""")
    data.load_splits(data.load_config("cfg.toml"), freeze=True)
    return tmp_path


def test_an_interrupted_run_resumes_to_the_same_weights(tiny):
    import torch

    from pawmatch import embed, train

    items = data.load_splits(data.load_config("cfg.toml"))[0]["train"]

    def fit(**kw):
        model, tf = embed.build("x")
        return model, train.fit(model, tf, items, 1.0, 12, seed=3, lr_backbone=1e-2, **kw)

    whole, log = fit()

    def crash(step, _model):
        if step == 8:
            raise KeyboardInterrupt

    state = Path("run.state")
    with pytest.raises(KeyboardInterrupt):
        fit(checkpoint=state, checkpoint_every=5, on_step=crash)
    resumed, log2 = fit(checkpoint=state, checkpoint_every=5)
    assert [r["arcface"] for r in log2] == [r["arcface"] for r in log]
    assert all(torch.equal(a, b) for a, b in zip(whole.state_dict().values(), resumed.state_dict().values()))
    model, tf = embed.build("x")
    with pytest.raises(ValueError, match="other settings"):
        train.fit(model, tf, items, 0.0, 12, seed=3, lr_backbone=1e-2, checkpoint=state)


def test_the_whole_study_runs_and_opens_the_test_set_once(tiny, monkeypatch):
    reads = []
    from pawmatch import embed

    test_paths = {p for p, _ in data.load_splits(data.load_config("cfg.toml"))[0]["test"]}
    encode = embed.encode
    monkeypatch.setattr(embed, "encode", lambda m, tf, paths, *a, **k: (reads.append(bool(test_paths & set(paths))),
                                                                       encode(m, tf, paths, *a, **k))[1])
    study.main("cfg.toml", "tune")
    study.main("cfg.toml", "final")
    assert not any(reads), "tuning or training read the locked test set"
    study.main("cfg.toml", "test")
    r = json.loads(study.RESULT.read_text())
    assert sum(reads) == 1 + 2 * 2 and len(r["tests"]["results"]) == 15
    assert len(r["models"]["arcface"]["rank1"]["per_seed"]) == 2 and "per_seed" not in r["models"]["frozen"]["rank1"]
    study.main("cfg.toml", "errors")
    assert Path("results/dogfacenet_study_errors.csv").read_text().startswith("n,query,matched,right")
    with pytest.raises(SystemExit, match="opened once"):
        study.main("cfg.toml", "test")
