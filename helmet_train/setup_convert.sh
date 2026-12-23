#!/bin/bash
# Prepare examples/helmet/convert_model in the Model Zoo (WSL side). The original
# examples/yolo26 folder is not touched. Run after export_onnx.py.
# Usage: bash setup_convert.sh [NAME]     (the same --name as export_onnx.py)
set -euo pipefail
NAME=${1:-helmet_webcam_y26s}
MZ=$HOME/radxa-npu/model-zoo/awnpu_model_zoo-v0.9.0-20260116-83a67d4b
CM=$MZ/examples/helmet/convert_model
mkdir -p "$CM" "$MZ/examples/helmet/model"
cd "$CM"
for s in pegasus_import.sh pegasus_quantize.sh pegasus_export_ovx_nbg.sh pegasus_inference.sh; do
    ln -sfn ../../../scripts_model_convert/$s $s
done
# same preprocessing settings as yolo26 (RGB, mean 0, scale 1/255, uint8 RGB preproc node,
# float32 outputs); only the calibration list differs
sed "s#^DATASET = .*#DATASET = '../dataset/calib_100/dataset.txt'#" \
    "$MZ/examples/yolo26/convert_model/config_yml.py" > config_yml.py
{
    echo '#!/bin/bash'
    echo "N=${NAME}_6"
    cat <<'EOF'
# Run INSIDE the npu-yolo-dev container, from this folder.
# The Allwinner scripts can return non-zero (popd) even on success, so check
# the files they produce instead of their exit codes.
export ACUITY_PATH=${ACUITY_PATH:-/root/acuity-toolkit-whl-6.30.22/bin}
export VIV_SDK=${VIV_SDK:-/root/Vivante_IDE/VivanteIDE5.11.0/cmdtools}
need() { [ -s "$1" ] || { echo "FAILED: $1 was not created"; exit 1; }; }
rm -f "$N.json" "$N.data" "${N}_pcq.quantize" "../model/${N}_pcq_a733.nb"   # stale outputs
./pegasus_import.sh "$N";                   need "$N.json"; need "$N.data"
./pegasus_quantize.sh "$N" pcq 100;         need "${N}_pcq.quantize"
./pegasus_export_ovx_nbg.sh "$N" pcq a733;  need "../model/${N}_pcq_a733.nb"
ls -la ../model/
EOF
} > convert_in_docker.sh
chmod +x convert_in_docker.sh config_yml.py
grep -n '^DATASET' config_yml.py
ls -la
