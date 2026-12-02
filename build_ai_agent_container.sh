#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-v1.0.0}"
INCLUDE_BASE="${2:-false}"   # Pass `true` only on first build to bundle ollama & pgvector
OUT_DIR="./dist/ai-agent-${VERSION}"
mkdir -p "${OUT_DIR}"

docker build -t "toll-ai-agent:${VERSION}" ./ai-agent
docker save "toll-ai-agent:${VERSION}" -o "${OUT_DIR}/ai-agent-image-${VERSION}.tar"

if [ "${INCLUDE_BASE}" = "true" ]; then
  docker pull ollama/ollama:latest
  docker pull pgvector/pgvector:pg16
  docker save ollama/ollama:latest pgvector/pgvector:pg16 \
    -o "${OUT_DIR}/central-base-images.tar"
fi

echo "[OK] Central container image(s) saved in ${OUT_DIR}"

