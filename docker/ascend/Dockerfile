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

# Megatron-LM-FL Ascend CI image, per the CI image format spec and the TE-FL
# ascend refresh (TransformerEngine-FL PR #168, including its 2026-12-10
# "refresh Ascend runtime and vendor wheel" commit 45dfa506): three stages,
# the validated Ascend runtime as BUILD_BASE_IMAGE, PYTHONPATH=/opt/triton on
# every pip install, and every Python dependency resolved from wheel metadata
# instead of hand-maintained pin files.
#
# Build from the repository root:
#   bash docker/build.sh --platform ascend --target dev
# or directly:
#   docker build --target dev -f docker/ascend/Dockerfile \
#     -t harbor.baai.ac.cn/flagos-dev/megatron-lm-fl:v0.18.2-ascend-ci-$(date +%Y%m%d%H%M) \
#     docker/ascend

# The pinned CANN 9.0.0 910C runtime (2026-12-09 build, build-infra cbcad97):
# Python 3.11, torch 2.10.0+cpu / torch-npu 2.10.0, FlagGems 5.4.0,
# FlagCX 0.14.1, and python3-config exposed in the venv (runtime #2301).
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c@sha256:31c1774baa9cf98c6ae3838d587cb3d0d7e1a1811f56c488716c845db1305018
# Vendor TE wheel. Republished on the Nexus on 2026-12-08 18:02 CST under
# the same version and filename (detected by the sha256 pin below); the
# replacement build also declares einops, which the original 2.13.0 wheel
# omitted. Otherwise the same torch/pydantic/importlib-metadata metadata;
# verified by inspection after the hash mismatch failed the build.
ARG NPU_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/packages/transformer-engine-npu/2.13.0/transformer_engine_npu-2.13.0-py3-none-any.whl#sha256=37e163ecaf7a1f23d6fda0e1f1fbc0c4564ea0476ecc21e7496e092c2a54e9c2
# TE-FL Python/plugin layer wheel (Nexus); provides the transformer_engine
# package that Megatron imports. Megatron's CI installs the Megatron checkout
# but not the TE-FL checkout, so unlike the TE-FL CI image this layer is
# baked in. Dependencies resolve from the wheel's own metadata.
ARG TE_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/packages/transformer-engine/2.17.0+fl.0.3.0/transformer_engine-2.17.0+fl.0.3.0-py3-none-any.whl#sha256=52dfe39c6d3109dbb0ebf1c8b35cc19efe4a8f74a0b1593806c790dc4ba9d42c
# FlagOS-built Megatron-LM-FL wheel from the FlagOS Nexus (cp311 matches the
# runtime's Python 3.11).
ARG MEGATRON_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/packages/megatron-core/0.18.2+0.3.0/megatron_core-0.18.2+0.3.0-cp311-cp311-linux_aarch64.whl#sha256=dd8a01b6055834a1705e5ece97263d2268a9fabc9c037bb915806228acc40fee

# ---------- base stage ----------
# Megatron runtime on top of the validated Ascend stack.
FROM ${BUILD_BASE_IMAGE} AS base

# Bash loads the runtime's CANN environment and default FlagTree compiler.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV TE_FL_SKIP_CUDA=1 NVTE_FRAMEWORK=pytorch NVTE_WITH_CUDA=0 \
    NVTE_WITH_MACA=0 NVTE_WITH_NCCL_EP=0 TE_WITH_NCCL=0 \
    TE_FL_PREFER=flagos TE_FL_REQUIRE_NPU_VENDOR=1 PIP_PROGRESS_BAR=off

ARG PIP_INDEX_URL=https://pypi.org/simple
# Index redundancy: the build node's egress gateway occasionally drops single
# PyPI index queries (observed for /simple/onnx/ during a build attempt while
# every other package resolved); the FlagOS PyPI proxy mirror is registered
# as an extra index so pip merges candidates from both and a transient
# gateway failure cannot break metadata resolution.
ARG PIP_EXTRA_INDEX_URL=https://resource.flagos.net/repository/pypi-proxy/simple
ENV PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}
ARG BUILD_BASE_IMAGE
ARG NPU_WHEEL_URL
ARG TE_WHEEL_URL
ARG MEGATRON_WHEEL_URL

# TransformerEngine NPU layer: let the vendor wheel resolve its dependencies.
# einops is declared by the wheel since its 2026-12-08 republish; the manual
# alongside-install that TE-FL PR #168 needed for the original wheel is no
# longer required.
RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir "${NPU_WHEEL_URL}"

# TE-FL Python/plugin layer (transformer_engine). Megatron imports
# transformer_engine, and unlike the TE-FL CI its setup script never
# installs the TE-FL checkout, so the FL layer is part of this image.
RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir "${TE_WHEEL_URL}"

# Megatron layer from the FlagOS-built wheel. The [mlm] extra resolves the
# pure-Python training stack (omegaconf, transformers, accelerate, tiktoken,
# ...) from the wheel's own metadata; requirements already satisfied by the
# runtime (torch, numpy, transformers) are left untouched by pip. [mlm] is
# preferred over [training] here because [training]'s datasets==5.0.1 pin
# drags pandas 3.x and with it numpy 2.x, replacing the runtime's validated
# numpy 1.26.4 (observed in the first build attempt); the [mlm] set matches
# the runtime without any hand-written pin files.
RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir \
      "megatron-core[mlm] @ ${MEGATRON_WHEEL_URL}"

# python3-config is exposed in the venv by the runtime itself since the
# 2026-12-09 rebuild (build-infra #2301); downstream images must not patch
# the base image's toolchain any more.

# Build-time verification: fail the image build if any layer is broken.
# Full TE imports (transformer_engine dispatch, NPU execution) are validated
# on-device by the unit groups; inside the build only device-independent
# imports and wheel metadata are checked. numpy resolves to 2.x through the
# TE wheel's onnx -> ml_dtypes chain; that matches the resolution TE-FL
# PR #168 validated on this same runtime (its CI installs the TE checkout
# with full metadata resolution and passed L2 on NPU). python3-config must
# be reachable in the venv (provided by the runtime since build-infra #2301);
# assert it rather than patch it.
RUN python -c 'import importlib.metadata as m; \
    assert m.version("megatron-core") == "0.18.2+0.3.0"; \
    assert m.version("transformer-engine") == "2.17.0+fl.0.3.0"; \
    assert m.version("transformer-engine-npu") == "2.13.0"; \
    print("wheel layers: megatron-core, transformer-engine fl, transformer-engine-npu")' \
    && command -v python3-config && python3-config --extension-suffix \
    && python -c 'import torch, torch_npu, megatron.core, omegaconf, numpy; \
    print("verified: torch", torch.__version__, "| torch_npu", torch_npu.__version__, "| numpy", numpy.__version__)'

WORKDIR /workspace
CMD ["bash"]
LABEL org.opencontainers.image.title="megatron-lm-fl" \
      org.opencontainers.image.base.name="${BUILD_BASE_IMAGE}" \
      io.flagos.accelerator.backend="ascend" \
      io.flagos.image.stage="base"

# ---------- dev stage ----------
# CI and development tools on top of the shared runtime layer. Mirrors the
# Megatron-LM-FL CI setup: the unit-group jobs install nothing at test time,
# so the collection surface (fastapi/starlette/uvicorn/griffe/tensorboard and
# the test dependencies of .github/scripts/set_env_ascend.sh) lives here.
# The collection set keeps the set_env_ascend.sh --no-deps split so the
# validated torch/protobuf/numpy versions in the runtime are never touched.
# absl-py: tensorboard 2.17's tensorflow_stub compat module imports absl at
# module scope, and megatron.rl.rl_utils imports torch.utils.tensorboard;
# without it the models unit group fails at collection (observed in the
# first test round).
# flash-linear-attention is deliberately NOT installed: the latest FLA
# release fails its deep imports on this runtime's vendor Triton (the ssm
# round-9 rerun produced 30 errors / 10 failures in gated_delta_net once
# the collection-time skip stopped firing), while without it those tests
# skip cleanly. Revisit when an NPU-compatible FLA build exists (megatron's
# own dev extra pins flash-linear-attention~=0.4.0 for the same reason).
FROM base AS dev

ARG PIP_INDEX_URL=https://pypi.org/simple

RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir \
      "pytest==8.3.5" pytest-mock pytest-asyncio coverage pytest-cov \
      pytest-xdist pytest-timeout pytest-json-report \
      mock anyio nltk msgpack httpx openai wandb wrapt ninja build absl-py \
    && PYTHONPATH=/opt/triton python -m pip install --no-cache-dir --no-deps \
      "tensorboard<2.18" fastapi starlette uvicorn griffe \
    && PYTHONPATH=/opt/triton python -m pip install --no-cache-dir ruff pre-commit \
    && python -c 'import pytest, fastapi, omegaconf; print("dev tooling verified")'

WORKDIR /workspace
LABEL io.flagos.image.stage="dev"

# ---------- test stage ----------
# Minimal smoke/SVT environment: the wheel-installed Megatron runtime above,
# deliberately without any dev-stage tooling.
FROM base AS test

WORKDIR /workspace
LABEL io.flagos.image.stage="test" \
      description="FlagOS Megatron-LM-FL Ascend minimal validation environment"
