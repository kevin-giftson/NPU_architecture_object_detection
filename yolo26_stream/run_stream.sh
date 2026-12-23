#!/bin/sh
# Run on the Radxa. Binds the HTTP server to the board's Tailscale IP only,
# so the stream is reachable from the tailnet but not from the local LAN/Internet.
#   ./run_stream.sh                 # camera /dev/video0, port 8080
#   ./run_stream.sh -token abc123   # additionally require ?token=abc123
#   BIND=0.0.0.0 ./run_stream.sh    # all interfaces (only on a trusted network)
cd "$(dirname "$0")" || exit 1
export LD_LIBRARY_PATH=/home/radxa/A733:$LD_LIBRARY_PATH
# Model, first one found: the helmet model trained on our own webcam captures,
# the earlier helmet model (Roboflow data), the COCO demo model.
#   MODEL=... LABELS=... ./run_stream.sh   to choose explicitly (LABELS empty = COCO names)
#   MODEL=model/helmet_y26s_pcq_a733.nb ./run_stream.sh   to go back to the earlier helmet model
if [ -z "$MODEL" ]; then
    if [ -f model/helmet_webcam_y26s_pcq_a733.nb ]; then
        MODEL=model/helmet_webcam_y26s_pcq_a733.nb
        LABELS=${LABELS:-helmet.labels}
    elif [ -f model/helmet_y26s_pcq_a733.nb ]; then
        MODEL=model/helmet_y26s_pcq_a733.nb
        LABELS=${LABELS:-helmet.labels}
    else
        MODEL=/home/radxa/yolo26_demo_linux_a733/model/yolo26s_6_pcq_a733.nb
    fi
fi
LABEL_ARGS=""
[ -n "$LABELS" ] && LABEL_ARGS="-labels $LABELS"
# Stable name survives USB re-enumeration (video0 -> video1 ...); fall back to /dev/video0.
if [ -z "$DEVICE" ]; then
    DEVICE=$(ls /dev/v4l/by-id/*-video-index0 2>/dev/null | head -n1)
    [ -z "$DEVICE" ] && DEVICE=/dev/video0
fi
PORT=${PORT:-8080}
FOURCC=${FOURCC:-YUYV}   # the USB2.0 PC CAMERA only offers YUYV (640x480 @ 30 fps max)
if [ -z "$BIND" ]; then
    BIND=$(tailscale ip -4 2>/dev/null | head -n1)
    [ -z "$BIND" ] && BIND=$(ip -4 -o addr show tailscale0 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
    [ -z "$BIND" ] && { echo "Tailscale IP not found; binding to 127.0.0.1 (set BIND=... to override)"; BIND=127.0.0.1; }
fi
echo "Open http://$BIND:$PORT/ in a browser on the tailnet"
echo "Model: $MODEL ${LABELS:+(labels: $LABELS)}"
exec ./yolo26_stream -nb "$MODEL" $LABEL_ARGS -d "$DEVICE" -fourcc "$FOURCC" -bind "$BIND" -p "$PORT" "$@"
