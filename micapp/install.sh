#!/bin/sh
# Install / update the EchoCancel tray as a systemd user service (starts with the desktop session).
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { uv venv -q --system-site-packages --python /usr/bin/python3 .venv; uv pip install -q --python .venv/bin/python onnxruntime; }
[ -f libecpw.so ] || ./build.sh
mkdir -p ~/.config/systemd/user
cp echocancel-tray.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now echocancel-tray.service
systemctl --user --no-pager status echocancel-tray.service | head -5
