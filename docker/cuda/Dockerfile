# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Build the CI image from the repository root with the shared entry point:
#   bash docker/build.sh --platform cuda --target dev
# or directly:
#   docker build --target dev -f docker/cuda/Dockerfile \
#     -t harbor.baai.ac.cn/flagos-dev/megatron-lm-fl:v0.18.2-cuda-dev-$(date +%Y%m%d%H%M) \
#     docker/cuda
#
# The base image is the TE-FL CUDA CI image: it already provides torch
# 2.13.0+cu130, TransformerEngine, Triton and FlagGems, and nothing installed
# below restates the version of an already-present package. Digest-pinned
# form of the tag transformer-engine-fl:v2.17.0-cuda-ci-20261201.
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-dev/transformer-engine-fl@sha256:a721f2a319565b360a8076c593f06f037835be03db1f488450ffd22adfb81cd4
# CUDA 13.0 toolchain matching the runtime's torch cu130 build. The base image
# ships nvcc 13.3, which the torch/apex build checks reject; the SDK below
# provides nvcc 13.0 so every extension is compiled with the upstream checks
# unchanged (no guard patching).
# COPY below reads the pinned SDK image directly, keeping exactly three
# stages in this Dockerfile: base, dev and test.

# ---------------- base stage ----------------
# Megatron runtime on top of the TE-FL stack.
FROM ${BUILD_BASE_IMAGE} AS base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
# Egress proxy for the git-hosted sources only (apex below; NVRx and
# Emerging-Optimizers in dev). Passed via --build-arg GIT_PROXY=... and
# applied as git's http.proxy through GIT_CONFIG_* so pip keeps its direct
# route to the index and the Nexus wheel host: a global HTTP(S)_PROXY makes
# pip tunnel resource.flagos.net through the proxy, which answers 403.
ARG GIT_PROXY=""
# FlagOS-built Megatron wheel (Nexus). Dependency resolution is delegated to
# the wheel's own metadata; the sha256 fragment pins the exact artifact.
ARG MEGATRON_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-nvidia/packages/megatron-core/0.18.2+0.3.0/megatron_core-0.18.2+0.3.0-cp312-cp312-linux_x86_64.whl#sha256=cc18b03f152dd4ff4e1a67e4562f1b2107e717362e0bebc03e72058ee0e9eb5d
ARG BUILD_BASE_IMAGE

# Compiled-extension refs, pinned to the versions validated in the R6 image
# build (log/Dockerfile.megatron-lm-fl-20261204).
ARG TORCH_CUDA_ARCH_LIST=8.0
ARG MAX_JOBS=48
# TE 2.17 accepts flash-attn <=2.8.3; 2.8.3.post2 exceeds that bound and
# leaves deterministic attention on the unfused backend.
ARG FLASH_ATTN_VERSION=2.8.3
ARG CAUSAL_CONV1D_VERSION=1.7.0
ARG MAMBA_SSM_VERSION=2.3.2.post1
ARG APEX_REF=4db540366dd9e3c1545825550685f630e3efbe01

# Megatron itself. The [mlm] extra resolves the pure-Python training stack
# (omegaconf, transformers, accelerate, tiktoken, ...) from the wheel's own
# metadata, with no hand-maintained pin files; requirements already satisfied
# by the base image (torch, numpy, packaging, psutil, transformers) are left
# untouched by pip. [mlm] is preferred over [training] because [training]'s
# datasets pin drags pandas and with it numpy 2.x, replacing the runtime's
# validated numpy 1.26.4 (first-build finding on the Ascend image, same
# wheel family). /opt/triton keeps precedence while pip imports the runtime
# backend during resolution.
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
    && python -m pip install --no-cache-dir \
         "megatron-core[mlm] @ ${MEGATRON_WHEEL_URL}"

# Imports the wheel metadata does not ship in any usable extra: wrapt is only
# declared in the checkout's test dependency-group, and fastapi /
# flash-linear-attention in the dev extra, whose remaining pins do not match
# this runtime. Install them alongside, unpinned, exactly like TE-FL's
# einops case (PR #168).
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
    && python -m pip install --no-cache-dir wrapt fastapi flash-linear-attention

# Matched CUDA 13.0 toolchain for every extension build below (and for the
# CI-time editable install of the checkout).
COPY --from=harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl@sha256:4dba012157b6e2ad0f24631def04d38899f8e647e2acfcdce68a926fffd3d3fe /usr/local/cuda-13.0/ /opt/cuda-sdk/
ENV CUDA_HOME=/opt/cuda-sdk \
    PATH="/opt/cuda-sdk/bin:${PATH}"

# CUDA extensions that must compile against the runtime's torch build; no
# prebuilt wheel exists for cu130 + torch 2.13 on this stack.
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
    && python -m pip install --no-cache-dir --no-build-isolation \
         "flash-attn==${FLASH_ATTN_VERSION}"

# Skip the package's GitHub release-wheel probe: a closed connection there
# aborts setup before its source-build fallback. Keep flash-attn cached in
# its own layer when another extension needs a retry.
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
    && CAUSAL_CONV1D_FORCE_BUILD=TRUE \
       python -m pip install --no-cache-dir --no-build-isolation \
         "causal-conv1d==${CAUSAL_CONV1D_VERSION}"

# mamba-ssm must not resolve its own dependencies: they pull the CUDA 12
# CUTLASS libraries into this CUDA 13 runtime (nv-ut-expand round 4 finding,
# which broke the flash_attn import chain). The cu13 CUTLASS build is
# installed in its place.
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
    && MAMBA_FORCE_BUILD=TRUE \
       python -m pip install --no-cache-dir --no-deps --no-build-isolation \
         "mamba-ssm==${MAMBA_SSM_VERSION}" \
    && python -m pip install --no-cache-dir nvidia-cutlass-dsl-libs-cu13

# The vllm-plugin-fl CUDA 13.0 SDK tree ships a reduced include set: the
# Megatron kernels vendored inside apex include <cuda_profiler_api.h>,
# which the SDK omits (first-build finding; flash-attn/causal-conv1d/
# mamba-ssm do not reference it, which is why they built fine). Backfill
# every header the SDK lacks from the base image's full CUDA 13.3 toolkit:
# cp -n never overwrites a header the SDK already ships, so the 13.0
# compile environment stays intact (R6 built the same apex ref against
# the 13.3 tree, proving the header set is sufficient).
RUN cp -n /usr/local/cuda-13.3/include/*.h /opt/cuda-sdk/include/ \
    && test -f /opt/cuda-sdk/include/cuda_profiler_api.h

# Apex supplies fused_weight_gradient_mlp_cuda (gradient accumulation
# fusion) and the FusedLayerNorm required by the local spec. Built from the
# pinned upstream ref with the upstream build checks unchanged; the git
# clone goes through the build node's egress proxy (git-only, see GIT_PROXY).
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
    && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.proxy \
         GIT_CONFIG_VALUE_0="${GIT_PROXY}" \
    && python -m pip install --no-cache-dir --no-deps --no-build-isolation \
         --config-settings "--build-option=--cpp_ext" \
         --config-settings "--build-option=--cuda_ext" \
         "git+https://github.com/NVIDIA/apex.git@${APEX_REF}"

# Build-time verification: fail the image build if any layer is broken.
RUN python -c 'import megatron.core, torch; import fused_weight_gradient_mlp_cuda' \
    && python -c 'from apex.normalization.fused_layer_norm import FusedLayerNormAffineFunction' \
    && python -c 'import omegaconf, wrapt, fastapi; import fla' \
    && python -c 'import flash_attn, causal_conv1d, mamba_ssm'

WORKDIR /workspace
CMD ["bash"]
LABEL org.opencontainers.image.title="megatron-lm-fl" \
      org.opencontainers.image.base.name="${BUILD_BASE_IMAGE}" \
      io.flagos.accelerator.backend="cuda" \
      io.flagos.image.stage="base"

# ---------------- dev stage ----------------
# CI and development tools on top of the shared runtime layer. The unit_group
# CI path installs nothing at test time (set_env_cuda.sh runs an empty case
# for it), so the entire test-collection surface lives here. Packages the
# TE-FL base image already ships (pytest, pytest-cov, coverage, tensorboard,
# transformers, einops, the onnx stack, and the python3-config wrapper) are
# deliberately not restated.
FROM base AS dev

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG GIT_PROXY=""

# Mirrors the verified dependency set of the R6 A100 validation
# (set_env_cuda.sh test_dependencies plus the NVRx and Emerging-Optimizers
# git installs), which the zero-install unit_group path can no longer do at
# test time. All unpinned; the runtime image already provides pytest,
# pytest-cov and coverage. The git clones go through the build node's
# egress proxy (git-only, see GIT_PROXY in the base stage).
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
    && export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.proxy \
         GIT_CONFIG_VALUE_0="${GIT_PROXY}" \
    && python -m pip install --no-cache-dir \
         pytest-mock pytest-asyncio pytest-xdist pytest-timeout pytest-json-report \
         mock anyio nltk msgpack httpx openai wandb boto3 \
         ruff pre-commit \
    && python -m pip install --no-cache-dir \
         "git+https://github.com/NVIDIA/nvidia-resiliency-ext.git@v0.6.0-main" \
         "git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.2.0" \
    && python -c 'import mock, anyio, nltk, msgpack, httpx, openai, wandb, boto3; \
         import nvidia_resiliency_ext; import emerging_optimizers; import pre_commit; \
         print("dev tooling verified")' \
    && ruff --version && pre-commit --version

WORKDIR /workspace
LABEL io.flagos.image.stage="dev"

# ---------------- test stage ----------------
# Minimal smoke/SVT environment: the wheel-installed Megatron runtime above,
# deliberately without any dev-stage tooling.
FROM base AS test

WORKDIR /workspace
LABEL io.flagos.image.stage="test" \
      description="FlagOS Megatron-LM-FL CUDA minimal validation environment"
