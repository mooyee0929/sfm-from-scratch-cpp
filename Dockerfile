# Build and test the library, CLI and Python bindings on a clean machine.
#   docker build -t sfm-from-scratch .
#   docker run --rm -v $PWD/data:/work/data sfm-from-scratch \
#       sfm reconstruct /work/data/eth3d/pipes/images -o /work/out \
#       --calibration /work/data/eth3d/pipes/dslr_calibration_undistorted
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libeigen3-dev \
      python3 python3-venv python3-dev curl bzip2 p7zip-full \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/sfm
COPY . .
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir numpy opencv-python-headless pillow pytest scipy pybind11
ENV PATH=/opt/venv/bin:$PATH \
    SFM_PYTHON=/opt/venv/bin/python \
    PYTHONPATH=/opt/sfm/python
RUN make build test JOBS=4 PYTHON=/opt/venv/bin/python \
    && cmake --install build --prefix /usr/local

WORKDIR /work
CMD ["sfm"]
