#!/usr/bin/env bash
# Installs the Xora GPU server on a rented Linux machine with an NVIDIA card.
#
#   ./install.sh                    everything this card can use
#   ./install.sh qwen aura h3       only these models (./install.sh --list shows all of them)
#   ./install.sh none               only the server: tools, Python and ComfyUI. Models then come from Xora's Engines
#                                   screen, with the Install buttons
#   HF_TOKEN=hf_... ./install.sh    also the models that ask for a Hugging Face account
#
# Starting it again continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"

say() { printf '\n%s\n' "$*"; }
fail() { printf '\n%s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || fail "Xora needs a 64-bit Linux server."
command -v nvidia-smi >/dev/null || fail "No NVIDIA driver was found. Rent a server with an NVIDIA card (24 GB or more)."

# The same folder that xora/settings.py uses.
if [ -z "${XORA_BIG:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ] && [[ "$PWD" != /workspace/* ]]; then XORA_BIG=/workspace/xora; else XORA_BIG="$PWD/big"; fi
fi
export XORA_BIG
export UV_CACHE_DIR="$XORA_BIG/uv/cache" UV_PYTHON_INSTALL_DIR="$XORA_BIG/uv/python"
mkdir -p "$XORA_BIG/bin" "$XORA_BIG/hf" "$XORA_BIG/models"

missing=()
for tool in git curl ffmpeg; do command -v "$tool" >/dev/null || missing+=("$tool"); done
if [ ${#missing[@]} -gt 0 ]; then
  say "Installing: ${missing[*]}"
  sudo=""; [ "$(id -u)" = 0 ] || sudo=sudo
  command -v apt-get >/dev/null || fail "Please install these programs first: ${missing[*]}"
  $sudo apt-get update -qq
  $sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl ca-certificates ffmpeg libgl1 libglib2.0-0
fi

if ! command -v uv >/dev/null && [ ! -x "$XORA_BIG/bin/uv" ]; then
  say "Getting uv, which installs Python"
  curl -LsSf https://astral.sh/uv/0.14.0/install.sh | env UV_INSTALL_DIR="$XORA_BIG/bin" UV_NO_MODIFY_PATH=1 sh
fi
export PATH="$XORA_BIG/bin:$PATH"

server="$XORA_BIG/envs/server"
say "Preparing the server"
uv venv --quiet --allow-existing --python 3.12 "$server"
uv pip install --quiet --python "$server/bin/python" -r requirements.txt

if [ "${1:-}" = "--list" ]; then exec "$server/bin/python" -m xora.fetch --list; fi

if [ -n "${HF_TOKEN:-}" ]; then
  # Kept on this server, so that the Install button in Xora can use it. Give it read access only.
  (umask 077; printf '%s' "$HF_TOKEN" > "$XORA_BIG/hf/token")
elif [ ! -s "$XORA_BIG/hf/token" ]; then
  say "No HF_TOKEN was given. FLUX.2 klein 4B is used instead of 9B, and the Indian-language voices are left out."
fi

"$server/bin/python" -m xora.envs main
if [ "${1:-}" = none ]; then
  say "The server is set up, without models. Start it with ./start.sh, connect it in Xora, and install the models on the Engines screen."
  exit 0
fi
models=("$@"); [ ${#models[@]} -gt 0 ] || models=(all)
status=0
"$server/bin/python" -m xora.fetch "${models[@]}" || status=$?

if [ "$status" = 0 ]; then say "Everything is installed. Start the server with ./start.sh"
else say "Some models are missing (see above). The server already works with the others: ./start.sh"; fi
exit "$status"
