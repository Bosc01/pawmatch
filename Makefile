CONFIG ?= configs/dogfacenet.toml
RUN ?= arcface_bh
PORT ?= 8000
STAGE ?= all
PY = venv/bin/python
BACKBONES = resnet50_in1k clip_vitb16 dinov2_vits14

.PHONY: data embed eval train study likeness rerank-head retrieve precision-test detect serve serve-local serve-check export cpp cpp-test bench bench-cuda test readme facts demo-assets demo demo-parity

data:
	$(PY) -m pawmatch.data $(CONFIG)

embed:
	for b in $(BACKBONES); do $(PY) -m pawmatch.embed $(CONFIG) $$b --corrupt || exit 1; done
	$(PY) -m pawmatch.embed $(CONFIG) dinov2_vits14 --splits train --patches
	$(PY) -m pawmatch.embed $(CONFIG) resnet50_in1k --splits test --patches

eval:
	for b in $(BACKBONES); do $(PY) -m pawmatch.evaluate $(CONFIG) $$b || exit 1; done

train:
	$(PY) -m pawmatch.train $(CONFIG) $(RUN)
	$(PY) -m pawmatch.embed $(CONFIG) dinov2_vits14 --run $(RUN) --corrupt
	$(PY) -m pawmatch.evaluate $(CONFIG) $(RUN)

study:
	$(PY) -m pawmatch.study configs/dogfacenet_train.toml $(STAGE)

likeness:
	$(PY) -m pawmatch.likeness configs/dogfacenet_train.toml

rerank-head:
	$(PY) -m pawmatch.xattn $(CONFIG) train
	$(PY) -m pawmatch.xattn $(CONFIG) score

retrieve:
	VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PY) -m pawmatch.retrieve $(CONFIG) m2_ann
	$(PY) -m pawmatch.retrieve $(CONFIG) m2_rerank m2_open_set m2_corruption
	$(PY) -m pawmatch.significance $(CONFIG)

detect:
	$(PY) -m pawmatch.detect $(CONFIG) speed
	$(PY) -m pawmatch.detect $(CONFIG)

serve:
	venv/bin/uvicorn --factory pawmatch.serve:build_release_app --port $(PORT)

serve-check:
	$(PY) -m pawmatch.release check

serve-local:
	PAWMATCH_CONFIG=$(CONFIG) venv/bin/uvicorn --factory pawmatch.serve:build_app --port $(PORT)

precision-test:
	$(PY) -m pawmatch.train $(CONFIG) precision_test

export:
	$(PY) -m pawmatch.export $(CONFIG)

cpp:
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
	cmake --build cpp/build -j

cpp-test: cpp
	ctest --test-dir cpp/build --output-on-failure

bench: cpp
	cpp/build/bench data/cache/m4/gallery.bin data/cache/m4/queries.bin > data/cache/m4/bench.json
	$(PY) -m pawmatch.export --report data/cache/m4/bench.json

bench-cuda:
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
	cmake --build cpp/build -j --target bench_cuda
	cpp/build/bench_cuda data/cache/m4/gallery.bin data/cache/m4/queries.bin > data/cache/m4/bench_cuda.json

# Browser demo. The npm package has no license file, so it is fetched from the same version's tag.
ORT_WEB = 1.31.1
demo-assets:
	rm -rf data/cache/ort-web && mkdir -p data/cache/ort-web
	cd data/cache/ort-web && npm pack --silent onnxruntime-web@$(ORT_WEB) && tar xzf *.tgz
	curl -fsSL https://raw.githubusercontent.com/microsoft/onnxruntime/v$(ORT_WEB)/LICENSE -o data/cache/ort-web/package/LICENSE
	$(PY) -m pawmatch.demo export data/cache/ort-web/package/dist

demo:
	$(PY) -m pawmatch.demo serve 8080

demo-parity:
	$(PY) -m pawmatch.demo parity

test:
	$(PY) -m pytest -q

readme:
	$(PY) -m pawmatch.report readme

facts:
	$(PY) -m pawmatch.report facts
