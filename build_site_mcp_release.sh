#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-v1.0.0}"
OUT_DIR="./dist/site-mcp-${VERSION}"
STAGE_DIR="${OUT_DIR}/stage"
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/config"

# 1. Package bin/ (Code & launcher scripts — safe to overwrite on upgrades)
cp ./site-mcp/site_server.py "${STAGE_DIR}/bin/"
cp ./site-mcp/run_mcp_container "${STAGE_DIR}/bin/"
chmod +x "${STAGE_DIR}/bin/run_mcp_container"
tar -czf "${OUT_DIR}/site-mcp-bin-${VERSION}.tar.gz" -C "${STAGE_DIR}" bin

# 2. Package config/ (Templates — deploy only on initial setup or config changes)
cat > "${STAGE_DIR}/config/site_mcp.env" << EOF
IMAGE_TAG=${VERSION}
SITE_ID=`hostname`
MCP_AUTH_TOKEN=CHANGE_ME_STRONG_SECRET
HOST_LOG_DIR=/ros2/runtime/logs
HOST_PROXY_BIN=/opt/ros2/bin
EOF
tar -czf "${OUT_DIR}/site-mcp-config-${VERSION}.tar.gz" -C "${STAGE_DIR}" config

rm -rf "${STAGE_DIR}"
echo "[OK] Lane bundles created:"
ls -lh "${OUT_DIR}"/site-mcp-*-${VERSION}.tar.gz

