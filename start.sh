#!/usr/bin/env bash
# Starts the Xora GPU server and shows its server code. Stop it with Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${XORA_BIG:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ] && [[ "$PWD" != /workspace/* ]]; then XORA_BIG=/workspace/xora; else XORA_BIG="$PWD/big"; fi
fi
export XORA_BIG PYTHONDONTWRITEBYTECODE=1
export PATH="$XORA_BIG/bin:$PATH"
[ -x "$XORA_BIG/envs/server/bin/python" ] || { echo "Run ./install.sh first." >&2; exit 1; }
exec "$XORA_BIG/envs/server/bin/python" -m xora
