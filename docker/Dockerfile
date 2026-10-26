# MemCliff: CPU-only llama.cpp image for memory-pressure experiments.
#
# Build (from the repo root):
#   docker build -t memcliff-llama:b11889 -f docker/Dockerfile .
#
# The llama.cpp version is pinned so every run uses the same code.
# GGML_NATIVE=ON tunes the build for the CPU of the machine that builds it,
# so build the image on the same machine that runs the experiments.

FROM ubuntu:24.04 AS build

ARG LLAMA_CPP_TAG=b11889
ARG GGML_NATIVE=ON

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch "${LLAMA_CPP_TAG}" https://github.com/ggml-org/llama.cpp /src/llama.cpp

WORKDIR /src/llama.cpp

# CPU only: no CUDA, so a memory cap on the container really limits where the weights live.
RUN cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE="${GGML_NATIVE}" \
      -DBUILD_SHARED_LIBS=OFF \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF \
 && cmake --build build -j"$(nproc)" --target llama-bench \
 && git rev-parse HEAD > /src/llama-cpp-commit.txt

FROM ubuntu:24.04

ARG LLAMA_CPP_TAG=b11889

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/llama.cpp/build/bin/llama-bench /usr/local/bin/llama-bench
COPY --from=build /src/llama-cpp-commit.txt /etc/llama-cpp-commit.txt

LABEL org.memcliff.llama_cpp_tag="${LLAMA_CPP_TAG}"

# The runner starts the container with "sleep infinity" and then runs
# llama-bench inside it with "docker exec", so the cgroup stays alive
# long enough to read its counters.
CMD ["sleep", "infinity"]
