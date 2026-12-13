# Build, test and benchmark entry points.
#   make build   - configure + compile (Release) with tests and Python bindings
#   make test    - C++ (Catch2 via ctest) and Python (pytest) tests
#   make bench   - BAL vs Ceres and ETH3D vs COLMAP, then results/RESULTS.md
#   make results - only re-render results/RESULTS.md from results/*.json
#   make data    - download BAL + ETH3D (about 2.1 GB)
PYTHON ?= python3
JOBS ?= 4
BUILD ?= build
ETH3D_SCENES ?= pipes meadow terrace office relief courtyard
PYBIND11_DIR := $(shell $(PYTHON) -m pybind11 --cmakedir 2>/dev/null)
PYTHON_EXE := $(shell $(PYTHON) -c "import sys; print(sys.executable)")

.PHONY: build test bench bench-bal bench-eth3d results data clean

build:
	cmake -S . -B $(BUILD) -DCMAKE_BUILD_TYPE=Release -DSFM_BUILD_PYTHON=ON \
	  -Dpybind11_DIR=$(PYBIND11_DIR) -DPython_EXECUTABLE=$(PYTHON_EXE)
	cmake --build $(BUILD) -j$(JOBS)

test: build
	cd $(BUILD) && ctest --output-on-failure -j$(JOBS)
	$(PYTHON) -m pytest -q

bench: build bench-bal bench-eth3d results

bench-bal:
	$(PYTHON) scripts/bench_bal.py

bench-eth3d:
	$(PYTHON) scripts/eval_eth3d.py --scenes $(ETH3D_SCENES)

results:
	$(PYTHON) scripts/render_results.py

data:
	bash scripts/download_data.sh

clean:
	rm -rf $(BUILD)
