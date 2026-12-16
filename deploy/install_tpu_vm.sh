#!/usr/bin/env bash
# Turnkey Cloud TPU v5p-8 VM installer for torad-tpu-serve (Ubuntu 22.04+ x86_64).
#
# Usage:
#   bash deploy/install_tpu_vm.sh             # installs ~/tpu_venv + ~/torad-serve/torad-tpu-serve
#   bash deploy/install_tpu_vm.sh --systemd   # also registers & starts user systemd service
set -euo pipefail

BINARY_URL="${TORAD_TPU_BINARY_URL:-https://models.torad.ai/releases/torad-tpu-serve/torad-tpu-serve-5e0783a-linux-x86_64.tar.gz}"
BINARY_SHA256="${TORAD_TPU_BINARY_SHA256:-5aca96df00b0c2fff65f78bde5b6897ed9d1102d2aeb7bf3967862496537e35c}"
VENV_DIR="${TORAD_TPU_VENV_DIR:-$HOME/tpu_venv}"
INSTALL_DIR="${TORAD_TPU_INSTALL_DIR:-$HOME/torad-serve}"
ENABLE_SYSTEMD=0

for arg in "$@"; do
  case "$arg" in
    --systemd) ENABLE_SYSTEMD=1 ;;
    -h|--help)
      echo "Usage: $0 [--systemd]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 64
      ;;
  esac
done

echo "[torad-tpu] Setting vm.max_map_count=4194304 (if passwordless sudo is available)..."
sudo -n sysctl -w vm.max_map_count=4194304 >/dev/null 2>&1 || true

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "[torad-tpu] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[torad-tpu] Creating Python 3.12 venv at $VENV_DIR..."
  uv venv --python 3.12 "$VENV_DIR"
fi

echo "[torad-tpu] Installing jax[tpu]==0.12.1 and serving runtime packages..."
uv pip install --python "$VENV_DIR/bin/python" \
  "jax[tpu]==0.12.1" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html \
  numpy ml_dtypes "tokenizers>=0.20,<1.0" fastapi uvicorn httpx anyio Pillow pypdfium2

TMP_TAR="$(mktemp /tmp/torad-tpu-serve.XXXXXX.tar.gz)"
trap 'rm -f "$TMP_TAR"' EXIT

echo "[torad-tpu] Downloading $BINARY_URL..."
curl -fsSL -o "$TMP_TAR" "$BINARY_URL"
if [ -n "$BINARY_SHA256" ]; then
  echo "${BINARY_SHA256}  ${TMP_TAR}" | sha256sum -c -
fi

mkdir -p "$INSTALL_DIR"
rm -rf "$INSTALL_DIR/torad-tpu-serve"
tar -xzf "$TMP_TAR" -C "$INSTALL_DIR"

echo "[torad-tpu] Installed to $INSTALL_DIR/torad-tpu-serve/torad-tpu-serve"

if [ "$ENABLE_SYSTEMD" -eq 1 ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  mkdir -p "$HOME/.config/systemd/user"
  cp "$SCRIPT_DIR/torad-tpu-serve.service" "$HOME/.config/systemd/user/torad-tpu-serve.service"
  systemctl --user daemon-reload
  systemctl --user enable --now torad-tpu-serve.service
  echo "[torad-tpu] Started systemd user service: systemctl --user status torad-tpu-serve.service"
else
  cat <<EOF

Ready! Start serving with:
  VIRTUAL_ENV="$VENV_DIR" "$INSTALL_DIR/torad-tpu-serve/torad-tpu-serve" \\
    --host 127.0.0.1 --port 8090 --model-id Inkling-2-Small \\
    --model "https://models.torad.ai/models/inkling2/inkling-2-small/official-14f2cb29a5/tpu-v5p-mixed-w3w4-cptq-p1-odd4-400k-20261210" \\
    --kv-mode k8v4_for --max-context 442368 --max-batch-size 32 --draft-depth 7
EOF
fi
