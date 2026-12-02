#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-v1.0.0}"
OUT_DIR="./dist/site-mcp-${VERSION}"
mkdir -p "${OUT_DIR}"

docker build -t "toll-site-mcp:${VERSION}" ./site-mcp
docker pull tecnativa/docker-socket-proxy:latest

docker save "toll-site-mcp:${VERSION}" tecnativa/docker-socket-proxy:latest \
  -o "${OUT_DIR}/site-mcp-images-${VERSION}.tar"

echo "[OK] Lane container image saved: ${OUT_DIR}/site-mcp-images-${VERSION}.tar"

