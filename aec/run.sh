#!/usr/bin/env bash
# Run the AEC3 echo canceller (standalone PipeWire process, private plugin dir).
# Creates virtual source "echocancel_mic". Ctrl-C / kill removes it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export SPA_PLUGIN_DIR="$ROOT/third_party/spa-plugins"
exec pipewire -c "$ROOT/aec/${1:-aec3.conf}"
