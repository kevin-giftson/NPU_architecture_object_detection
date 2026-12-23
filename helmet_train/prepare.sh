#!/bin/bash
# Copy the Roboflow helmet dataset into the WSL filesystem (much faster I/O than /mnt/d)
# and write a data.yaml with our class names. Class ids are unchanged:
#   0 = Helmet    -> helmet_on (head wearing a helmet)
#   1 = No Helmet -> no_helmet (bare head)
set -euo pipefail
SRC="/mnt/d/EXPLORES/object detection helmet/Safety Helmet.v4-data160.yolo26"
DST="$HOME/helmet/data/safety_helmet_v4"
mkdir -p "$DST"
for s in train valid test; do
    rsync -a "$SRC/$s/" "$DST/$s/" 2>/dev/null || cp -r "$SRC/$s" "$DST/"
done
cat > "$DST/data.yaml" <<EOF
# Source: https://universe.roboflow.com/helmet-tf/safety-helmet-4mhdt/dataset/4 (CC BY 4.0)
path: $DST
train: train/images
val: valid/images
test: test/images
nc: 2
names:
  0: helmet_on
  1: no_helmet
EOF
for s in train valid test; do echo "$s: $(ls "$DST/$s/images" | wc -l) images, $(ls "$DST/$s/labels" | wc -l) labels"; done
df -h "$HOME" | tail -1; free -g | sed -n 2p; nproc
