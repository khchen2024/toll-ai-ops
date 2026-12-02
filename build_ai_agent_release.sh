#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-v1.0.0}"
OUT_DIR="./dist/ai-agent-${VERSION}"
STAGE_DIR="${OUT_DIR}/stage"
rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/config"

# 1. Package bin/ (Agent code, CLI, and container launcher)
cp ./ai-agent/agent.py "${STAGE_DIR}/bin/"
cp ./ai-agent/run_ai_container "${STAGE_DIR}/bin/"
cp ./ai-agent/toll-ask "${STAGE_DIR}/bin/"
chmod +x "${STAGE_DIR}/bin/run_ai_container" "${STAGE_DIR}/bin/toll-ask"
tar -czf "${OUT_DIR}/ai-agent-bin-${VERSION}.tar.gz" -C "${STAGE_DIR}" bin

# 2. Package config/ (Templates — deploy only on initial setup or config changes)
cat > "${STAGE_DIR}/config/ai_stack.env" << EOF
IMAGE_TAG=${VERSION}
POSTGRES_USER=aiagent
POSTGRES_PASSWORD=CHANGE_ME_DB_PASS
POSTGRES_DB=toll_knowledge
DATABASE_URL=postgresql://aiagent:CHANGE_ME_DB_PASS@ai-pgvector:5432/toll_knowledge
OLLAMA_BASE_URL=http://ollama:11434
MODEL_NAME=qwen2.5:14b
EMBED_MODEL=nomic-embed-text
MCP_AUTH_TOKEN=CHANGE_ME_STRONG_SECRET
ENABLE_WEBUI=false
EOF

cat > "${STAGE_DIR}/config/sites.yaml" << EOF
sites:
  LAM-105-CROFTON-PZC: "http://10.10.105"
EOF
tar -czf "${OUT_DIR}/ai-agent-config-${VERSION}.tar.gz" -C "${STAGE_DIR}" config

rm -rf "${STAGE_DIR}"
echo "[OK] Central bundles created:"
ls -lh "${OUT_DIR}"/ai-agent-*-${VERSION}.tar.gz

