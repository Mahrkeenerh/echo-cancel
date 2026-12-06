#!/usr/bin/env bash
# Listen to the mic on headphones while the speakers keep playing.
#   scripts/monitor_mic.sh [headphone-sink] [mic-source]
# Defaults: WH-1000XM4 (Bluetooth) and the HyperX SoloCast 2. Ctrl+C to stop.
set -euo pipefail
SINK="${1:-bluez_output.88_C9_E8_87_8A_12.1}"
MIC="${2:-alsa_input.usb-HP__Inc_HyperX_SoloCast_2_C1W6271NX9-00.analog-stereo}"
SPEAKERS="alsa_output.pci-0000_0c_00.4.analog-stereo"

pactl list short sinks | grep -q "^[0-9]*\s$SINK\s" || {
  echo "headphones '$SINK' not found - connect them first. Available sinks:"; pactl list short sinks; exit 1; }

# Connecting the XM4 makes it the default sink/source; keep speakers + SoloCast as defaults
# so music stays on the speakers and nothing opens the XM4 mic (which would force low-quality HFP).
pactl set-default-sink "$SPEAKERS"
pactl set-default-source "$MIC"

echo "mic -> $SINK   (Ctrl+C to stop)"
exec pw-loopback \
  --capture-props="target.object=$MIC node.description=EchoCancel-mic-monitor-in" \
  --playback-props="target.object=$SINK node.description=EchoCancel-mic-monitor node.dont-reconnect=true"
