#!/bin/bash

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

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
platform="${PLATFORM:-cuda}"
target=dev
image_name="${IMAGE_NAME:-harbor.baai.ac.cn/flagos-dev/megatron-lm-fl}"
image_tag=""
options=()

usage() {
    cat <<'EOF'
Usage: bash docker/build.sh [--platform cuda|ascend] [--target base|dev|test]
       [--image-name NAME] [--image-tag TAG] [--no-cache]

Defaults to the CUDA dev image with a timestamped tag.
Each Dockerfile supplies its own base image, wheel URLs and package index.
Optional environment overrides:
  BUILD_BASE_IMAGE, MEGATRON_WHEEL_URL, PIP_INDEX_URL
  CUDA: GIT_PROXY (Git only), FLASH_ATTN_VERSION
  Ascend: NPU_WHEEL_URL, TE_WHEEL_URL, PIP_EXTRA_INDEX_URL
EOF
}

fail() {
    printf 'ERROR: %s\n' "$1" >&2
    exit 1
}

while (( $# )); do
    case "$1" in
        --platform|--target|--image-name|--image-tag)
            [[ -n "${2:-}" && "$2" != --* ]] || fail "Missing value for $1"
            case "$1" in
                --platform) platform="$2" ;;
                --target) target="$2" ;;
                --image-name) image_name="$2" ;;
                --image-tag) image_tag="$2" ;;
            esac
            shift 2 ;;
        --no-cache) options+=(--no-cache); shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown argument: $1" ;;
    esac
done

case "$target" in
    base|dev|test) ;;
    *) fail "Invalid target: $target" ;;
esac

args=(BUILD_BASE_IMAGE MEGATRON_WHEEL_URL PIP_INDEX_URL)
tag_stage="$target"
case "$platform" in
    cuda) args+=(GIT_PROXY FLASH_ATTN_VERSION) ;;
    ascend)
        args+=(NPU_WHEEL_URL TE_WHEEL_URL PIP_EXTRA_INDEX_URL)
        if [[ "$target" == dev ]]; then
            tag_stage=ci
        fi
        ;;
    *) fail "Unsupported platform: $platform" ;;
esac
for name in "${args[@]}"; do
    if [[ -n "${!name:-}" ]]; then
        options+=(--build-arg "$name")
    fi
done

context="$script_dir/$platform"
if [[ -z "$image_tag" ]]; then
    image_tag="v${MEGATRON_VERSION:-0.18.2}-$platform-$tag_stage-$(date +%Y%m%d%H%M)"
fi
printf 'Building %s:%s (target %s)\n' "$image_name" "$image_tag" "$target"
docker build -f "$context/Dockerfile" --target "$target" "${options[@]}" \
    -t "$image_name:$image_tag" "$context"
