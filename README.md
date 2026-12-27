# PawMatch

<!-- problem:start -->
US shelters and rescues took in an estimated 5.8 million dogs and cats in 2025 and returned 638,000 of them to their owners (Shelter Animals Count, 2025 Annual Data Report). In a 2009 study of 53 shelters, microchipped stray dogs went home 52.2% of the time, against 21.9% for all stray dogs (Lord et al., J Am Vet Med Assoc 2009). Sources and caveats are in `results/external.json`.
<!-- problem:end -->

**[Try the demo](https://bosc01.github.io/pawmatch/)** with your own dog photo. It runs the fine-tuned model in your browser, and the photo stays on your device.

<!-- demo:start -->
Checked against the Python pipeline on validation photos, in Chrome 159: the browser gives the same top match on 200 of 200 DogFaceNet photos, 100 of 100 full-size Oxford photos, and 18 of 20 large sideways photos. The lowest cosine similarity between the two embeddings of a photo is 0.9911. Every figure is in `results/demo_parity.json`.
<!-- demo:end -->

PawMatch takes a photo of a found dog and ranks the most likely lost dogs, with a confidence label on the top match. It is open-set: the right dog may not be in the gallery at all.

**Working today:** a trained dog-head detector, a fine-tuned DINOv2 matching model, a FastAPI service that runs both, and an exact top-100 scorer in C++ (SIMD) and CUDA.

**Not done yet:** training on PetFace. The study below is the only re-identification result reported here; earlier DogFaceNet development runs are in `results/dev/`.

## How it works

```mermaid
flowchart LR
    A[Found-dog photo] --> B[Dog-head detector<br/>Faster R-CNN]
    B --> C[Square crop<br/>or whole photo]
    C --> D[Fine-tuned DINOv2 ViT-S/14<br/>embedding]
    D --> E[Exact search<br/>over the gallery]
    E --> F[Ranked dogs and a<br/>confidence label]
```

The demo service returns the top five and searches its 277-dog gallery with NumPy. The exact top-100 scorers in C++ and CUDA are built and benchmarked separately, below, and are not wired into the service yet.

## Dog-head detector

<!-- detector:start -->
Dog-head detection on 1,245 held-out Oxford-IIIT Pet photos, recall at IoU 0.5 with 95% bootstrap intervals. Latency is p50 at batch 1 on the CPU (Apple M5, 24 GB RAM), measured only for the trained detector.

| Detector | Recall at IoU 0.5 | Size (MB) | p50 latency (ms) |
|---|---|---|---|
| OWL-ViT, zero-shot baseline | 31.00% (28.59 to 33.50) | | |
| Faster R-CNN, trained here | 98.15% (97.35 to 98.88) | 76.0 | 222.4 |
| Faster R-CNN, int8 | 97.59% (96.79 to 98.40) | 21.0 | 97.4 |
<!-- detector:end -->

The detector trains and tests on Oxford-IIIT Pet photos, so this is in-distribution recall. Transfer to real found-dog photos is not measured. Method and every run: [results/quantization.md](results/quantization.md).

## One match, end to end

The first of the four sample photos in the browser demo. They were drawn with a fixed seed and not picked for their results:

| Query photo | Top match in the gallery |
|---|---|
| ![Query photo of a dog's face](docs/images/dogfacenet/match_query.jpg) | ![Gallery photo of the same dog](docs/images/dogfacenet/match_top1.jpg) |

The service runs the model, detector, and gallery that the browser demo publishes, in ONNX Runtime. It needs Python 3.12 or later, and no PyTorch or dataset. The first start downloads about 80 MB and checks every file against [demo/manifest.json](demo/manifest.json).

```bash
python3 -m venv venv && venv/bin/pip install -r requirements-serve.txt
make serve
```

In a second terminal:

```bash
curl -F photo=@docs/images/dogfacenet/match_query.jpg localhost:8000/match
```

```json
{
  "matches": [
    {"rank": 1, "dog_id": "65", "score": 0.9699, "image_url": "/gallery/65.jpg"},
    {"rank": 2, "dog_id": "586", "score": 0.5906, "image_url": "/gallery/586.jpg"},
    {"rank": 3, "dog_id": "161", "score": 0.5245, "image_url": "/gallery/161.jpg"}
  ],
  "confidence": "confident_match",
  "confidence_threshold": 0.6798,
  "operating_point": {"gallery_far": 0.1, "gallery_size": 277},
  "face": {"route": "whole_photo_box_covers_most", "score": 0.9985}
}
```

Dog 65 is the right dog. The response is shortened and rounded; the full one, and how it was recorded, is in [docs/match_example.json](docs/match_example.json). This is an easy case: the two photos look like they were taken moments apart, and a lost dog's photos would not be. It shows what the service returns, not how often it is right. Photos: DogFaceNet, CC BY 4.0, Guillaume Mougeot, [doi:10.5281/zenodo.12578449](https://doi.org/10.5281/zenodo.12578449).

Does the service run the model that was tested? `make serve-check` embeds all 277 gallery photos again and compares them with the published embeddings, which PyTorch made on another machine. 275 of 277 have a cosine similarity above 0.99, the lowest is 0.968, and each photo is closest to its own embedding ([results/service_check.json](results/service_check.json)). This shows agreement, not accuracy; accuracy is measured in the study below.

## Does fine-tuning beat the frozen model?

A controlled study on DogFaceNet: a frozen DINOv2 baseline against an ArcFace fine-tune, with and without batch-hard mining. Learning rate and step count are chosen on validation dogs, each fine-tune runs with three seeds, and the test set is locked and opened once.

<!-- study:start -->
Rank-1 on the locked test set: frozen 81.09%, arcface 93.84% (above frozen), arcface_bh 93.92% (above frozen).

1,343 queries over 277 dogs, none seen in training or validation. Fine-tuned rows are the mean of 3 seeds, with 95% bootstrap intervals over dogs. Both fine-tunes use 800 steps and backbone learning rate 3e-05, chosen on validation. Apple M5, 24 GB RAM.

| Model | Rank-1 | Rank-5 | mAP | Open-set rank-1 | TAR at 1% target FAR |
|---|---|---|---|---|---|
| Frozen DINOv2 ViT-S/14 | 81.09% (76.45 to 85.33) | 92.78% (89.29 to 95.75) | 83.11% (80.65 to 85.20) | 84.98% (79.71 to 90.03) | 78.59% (72.88 to 84.84) |
| ArcFace fine-tune | 93.84% (91.56 to 95.94), seed SD 0.35 | 98.49% (97.68 to 99.16), seed SD 0.11 | 94.42% (93.11 to 95.61), seed SD 0.05 | 94.61% (91.80 to 97.30), seed SD 0.36 | 96.41% (94.56 to 98.03), seed SD 0.24 |
| ArcFace + batch-hard mining | 93.92% (91.53 to 96.04), seed SD 0.26 | 98.66% (97.88 to 99.31), seed SD 0.13 | 94.49% (93.17 to 95.66), seed SD 0.03 | 94.80% (92.03 to 97.43), seed SD 0.41 | 96.45% (94.61 to 98.05), seed SD 0.16 |
<!-- study:end -->

Batch-hard mining was not significantly better than plain ArcFace on any of the five metrics. DogFaceNet photos are tight face crops, not lost-dog reports, so these numbers do not predict accuracy on real found-dog photos.

Building the split turned up nine dogs that DogFaceNet files under two different IDs, with the same photos in both. In the earlier development split, seven of those pairs sat on two sides of a split, three of them across train and test. `splits/dogfacenet_aliases.json` merges them before the new split is drawn, and `scripts/find_duplicate_dogs.py` finds the candidates.

### When the two photos do not look alike

DogFaceNet has near-identical photos of the same dog, which make matching easy. This splits the published rank-1 by how alike the query and the gallery photo look in plain pixels, with no model involved.

<!-- likeness:start -->
| Query and gallery photo | Queries | Frozen rank-1 | ArcFace rank-1 | Gain (points) |
|---|---|---|---|---|
| Least alike fifth | 269 | 66.91% (58.43 to 74.90) | 90.71% (85.09 to 95.00) | 23.8 |
| Second fifth | 269 | 73.98% (66.44 to 81.37) | 93.06% (89.84 to 96.30) | 19.1 |
| Middle fifth | 268 | 79.48% (73.59 to 85.38) | 92.41% (88.71 to 95.43) | 12.9 |
| Fourth fifth | 269 | 87.36% (82.15 to 92.28) | 95.29% (92.36 to 97.90) | 7.9 |
| Most alike fifth | 268 | 97.76% (95.92 to 99.27) | 97.76% (96.03 to 99.24) | 0.0, not significant |
| All, without look-alikes | 1,079 | 77.02% (71.95 to 81.94) | 92.89% (90.25 to 95.44) | 15.9 |
| All (published above) | 1,343 | 81.09% (76.45 to 85.33) | 93.84% (91.56 to 95.94) | 12.8 |
<!-- likeness:end -->

Fine-tuning adds nothing on near-identical photos and the most on photos that differ in place, light, or pose. Look-alikes are pairs more alike than 99% of photo pairs of different dogs. This breakdown was decided on after the test set was opened, and reuses its saved results; the rules were fixed before any score was read this way (`decisions.md`). Photos that look different can still come from the same day. Every figure is in [results/photo_likeness.json](results/photo_likeness.json).

## Re-identification on PetFace

<!-- m1:start -->
No PetFace results yet.
<!-- m1:end -->

## C++ serving

<!-- m4:start -->
Apple M5, 24 GB RAM, 1 thread, top 100, one query at a time. Each figure is the median across 3 rounds of that round's percentile over 10,000 queries. Gallery 1,000 rows: 1,000 real and 0 synthetic, 10,000 rows: 7,013 real and 2,987 synthetic, 50,000 rows: 7,013 real and 42,987 synthetic; synthetic rows are random unit vectors, and brute-force latency does not depend on vector values. Real rows are dogfacenet dinov2_vits14 embeddings.

| Gallery | Version | p50 (us) | p99 (us) | p99.9 (us) | Heap allocations per query |
|---|---|---|---|---|---|
| 1,000 | v0_naive | 216.0 | 249.4 | 329.7 | 3 |
| 1,000 | v1_simd | 37.2 | 39.8 | 68.6 | 3 |
| 1,000 | v2_prealloc | 40.7 | 67.1 | 99.8 | 0 |
| 1,000 | v3_heap | 50.8 | 66.1 | 114.6 | 0 |
| 1,000 | v4_blocked | 48.5 | 54.6 | 84.9 | 0 |
| 1,000 | v5_ilp | 43.5 | 62.4 | 476.0 | 0 |
| 10,000 | v0_naive | 1667.3 | 3238.5 | 4833.6 | 3 |
| 10,000 | v1_simd | 342.4 | 403.7 | 656.5 | 3 |
| 10,000 | v2_prealloc | 372.6 | 445.5 | 480.0 | 0 |
| 10,000 | v3_heap | 402.4 | 680.5 | 953.7 | 0 |
| 10,000 | v4_blocked | 371.2 | 742.8 | 1066.8 | 0 |
| 10,000 | v5_ilp | 323.5 | 341.4 | 350.1 | 0 |
| 50,000 | v0_naive | 8568.5 | 13105.5 | 21925.8 | 3 |
| 50,000 | v1_simd | 1855.7 | 3980.8 | 9310.7 | 3 |
| 50,000 | v2_prealloc | 1959.5 | 4126.6 | 8707.1 | 0 |
| 50,000 | v3_heap | 1877.9 | 3535.5 | 8137.2 | 0 |
| 50,000 | v4_blocked | 2028.5 | 4257.6 | 10708.6 | 0 |
| 50,000 | v5_ilp | 1802.5 | 3171.9 | 6640.3 | 0 |
<!-- m4:end -->

### CUDA

<!-- cuda:start -->
Tesla T4 (15,360 MiB), against one thread of a 2.00GHz Intel Xeon on a shared Colab VM (2 vCPUs), top 100, one query at a time. Each figure is the median across 5 runs of that run's percentile over 1,000 queries. Gallery 10,000 rows: 7,013 real and 2,987 synthetic, 100,000 rows: 7,013 real and 92,987 synthetic. The CUDA top 100 differs from the AVX2 version, compared bit for bit, on 0 of 1,000 queries at 10,000 rows and 0 of 1,000 queries at 100,000 rows. The CPU is shared, so its timings do not compare with the Apple M5 table above.

| Gallery | Version | p50 (us) | p99 (us) |
|---|---|---|---|
| 10,000 | CPU scalar | 4,716.7 | 5,499.1 |
| 10,000 | CPU AVX2 | 683.8 | 929.8 |
| 10,000 | CUDA, with transfers | 197.7 | 221.0 |
| 10,000 | CUDA, kernel only | 171.1 | 181.9 |
| 100,000 | CPU scalar | 47,587.6 | 53,777.0 |
| 100,000 | CPU AVX2 | 13,385.6 | 17,862.2 |
| 100,000 | CUDA, with transfers | 827.8 | 854.2 |
| 100,000 | CUDA, kernel only | 806.9 | 822.3 |
<!-- cuda:end -->

Every run, the hardware, and the exact commands: [results/cuda.md](results/cuda.md).

## PetFace terms

Permission was received by email from the PetFace authors on October 14, 2026; DATA.md paraphrases the terms. Non-commercial use only: every model trained on PetFace, including its checkpoints, is for non-commercial use only and is marked so in its metadata. Commercial use is defined broadly. It includes indirect revenue, subscriptions, advertising, and anything offered by or for a for-profit company. No redistribution, and nothing that amounts to it: no PetFace images, embeddings, or checkpoints are in this repository, and a test enforces it. PetFace sample images never appear in this README or the docs. When PetFace runs on a rented GPU machine, that machine stays private, and `scripts/cloud_finetune.sh` deletes the PetFace data from it after the run. With a PetFace gallery, the demo service returns IDs and scores only; any images shown come from DogFaceNet.

## Note on the vecstore ablation

On DogFaceNet development data, vecstore's brute-force search measured faster than FAISS `IndexFlatIP`, with both pinned to one thread. vecstore calls NumPy, and this NumPy build runs its matrix-vector product in Apple Accelerate, while FAISS uses its own SIMD loop. The win belongs to Accelerate, not to vecstore's code, and it is not claimed as a project result.

`make readme` generates the tables above from `results/*.json`. DogFaceNet runs used to build and test the pipeline are written to `results/dev/` and never appear here, unlike the pre-registered study above; `tests/test_report.py` enforces that.

## Running

```
make data        # build, check, and freeze the identity-disjoint split
make embed       # cache embeddings, corrupted test sets, and patch features
make eval        # Milestone 1 metrics with bootstrap intervals
make train       # fine-tune (smoke steps only outside PetFace)
make study       # DogFaceNet training study; resumes if interrupted (STAGE=estimate for hours)
make likeness    # the study's rank-1, split by how alike the two photos look
make rerank-head # cross-attention rerank head (20-step cap outside PetFace)
make retrieve    # Milestone 2: stage 1, rerank, open set, corruptions, significance
make detect      # face detector timing and detection failure on the corruption set
make serve       # POST /match with the published models (PORT=8000 by default)
make serve-check # the served model against the published gallery embeddings
make serve-local # the same service with this machine's dataset and checkpoint
make export      # flat binary fixtures for the C++ scorer
make cpp-test    # GoogleTest parity, top-k, and allocation tests
make bench       # C++ latency benchmark
make demo-assets # export the browser demo files (needs npm)
make demo        # serve the browser demo on port 8080
make demo-parity # browser pipeline against the Python pipeline, in Chrome
make test        # Python tests
```

Every Python target reads `CONFIG`, which defaults to `configs/dogfacenet.toml`. Use `CONFIG=configs/petface.toml` for PetFace.

## License

The code is under the [MIT license](LICENSE). The license does not cover data or trained models: DogFaceNet is CC BY 4.0, Oxford-IIIT Pet is CC BY-SA 4.0, and PetFace, with any model trained on it, is for non-commercial use only. See [DATA.md](DATA.md). [NOTICE](NOTICE) covers the models and photos in the browser demo; its dog-head detector is CC BY-SA 4.0.

## Plan, data, and decisions

See [BRIEF.md](BRIEF.md) for the plan and every decision, [decisions.md](decisions.md) for the reasoning, and [DATA.md](DATA.md) for data access and protocols.
