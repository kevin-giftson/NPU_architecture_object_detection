# Helmet detection on an edge NPU

Real-time safety-helmet detection on a **Radxa Cubie A7Z** (Allwinner A733). A USB webcam feeds a YOLO26s model that runs on the board's built-in NPU, and the annotated video is streamed to any browser. No cloud and no PC are needed for inference.

```
USB webcam -> letterbox -> YOLO26s INT8 on the A733 NPU -> decode + NMS -> boxes -> MJPEG over HTTP -> browser
```

| Class | Meaning | Box |
|---|---|---|
| `helmet_on` | head wearing a helmet | green |
| `no_helmet` | bare head | red, plus a "NO HELMET: n" banner |

Boxes are drawn on heads, so a helmet carried in the hand should not count as worn.

## Results

| Item | Measured |
|---|---|
| NPU inference | about 32 ms per frame (640x640, INT8) |
| Whole pipeline | 17-19 FPS measured with the 80-class COCO model; about 8 FPS when the webcam slows down in dim light |
| Building-site model (`helmet_y26s`) | mAP50 0.937 on 500 held-out photos; finds 90% of bare heads at confidence 0.4 |
| Webcam model (`helmet_webcam_y26s`) | mAP50 1.00 on 120 held-out webcam frames |

**Read the webcam score with care.** Its test frames show the same people and rooms as its training frames, and every helmet in them is yellow. Expect lower accuracy with new people, places or helmet colours. The building-site model has seen several helmet colours, but misses heads very close to the camera.

## Repository layout

| Path | Contents |
|---|---|
| `yolo26_stream/` | C++ app for the board: camera, NPU, NMS, web stream |
| `yolo26_stream/dist/yolo26_stream_a733/model/` | Converted NPU models (`.nb`) |
| `helmet_train/` | Python tools: collect, label, train, evaluate, export |
| `helmet_train/models/` | Trained PyTorch weights (`.pt`) |
| `docs/BOARD_TESTING_GUIDE.md` | Step-by-step guide for running and testing a prepared board |

Photos and datasets are not included, because they show people's faces or belong to others.

## Run it on a prepared board

```bash
cd ~/yolo26_stream_a733
./run_stream.sh
```

Open the address it prints, `http://BOARD_IP:8080/`. See the [testing guide](docs/BOARD_TESTING_GUIDE.md) for the full steps.

The script serves the video on the board's Tailscale address only. Do not expose port 8080 to the internet; add `-token SOMETHING` to require a token in the URL.

## Set up a new board

You need Ubuntu (or WSL) on an x86 PC and two Allwinner packages that are not part of this repository:

- **AWNPU Model Zoo v0.9.0**, unpacked in `~/radxa-npu/model-zoo/`. It provides the NPU runtime, OpenCV 4.9.0 for ARM64 and the toolchain file.
- **gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu**, unpacked in the Model Zoo's `0-toolchains/` folder.

```bash
# 1. Cross-compile (on the PC)
bash yolo26_stream/build.sh

# 2. Copy the app, the models and the NPU runtime libraries to the board
MZ=~/radxa-npu/model-zoo/awnpu_model_zoo-v0.9.0-20260116-83a67d4b
scp -r ~/radxa-npu/build_yolo26_stream/install/yolo26_stream_a733 radxa@BOARD_IP:~/
scp -r yolo26_stream/dist/yolo26_stream_a733/model radxa@BOARD_IP:~/yolo26_stream_a733/
scp -r $MZ/common/npuruntime/lib_linux_aarch64/A733 radxa@BOARD_IP:~/
```

`run_stream.sh` expects the runtime libraries in `/home/radxa/A733`.

## Train your own model

Install the tools with `pip install -r requirements.txt`. Training needs an NVIDIA GPU with a CUDA build of PyTorch.

| Step | Script | Purpose |
|---|---|---|
| 1 | `collect_data.py` | Capture webcam photos |
| 2 | `autolabel.py`, `annotate.py` | Pre-label, then correct the boxes by hand |
| 3 | `make_split.py` | Split into train, valid and test |
| 4 | `train_webcam.py` | Fine-tune on webcam photos (`train.py` trains on the public dataset) |
| 5 | `evaluate.py`, `webcam_test.py` | Check scores per class, then try it live |
| 6 | `export_onnx.py`, `setup_convert.sh` | Export to ONNX and prepare the NPU conversion |

`autolabel.py` decides the class by helmet-yellow, so adapt it for other helmet colours. Each script explains its options at the top of the file. Some paths are set for the original PC and may need changing.

**NPU conversion** runs in Allwinner's `ubuntu-npu:v2.0.10.2` Docker image, with the Model Zoo mounted. After step 6, run this in the container, inside `examples/helmet/convert_model`:

```bash
./convert_in_docker.sh
```

Rename the resulting `helmet_webcam_y26s_6_pcq_a733.nb` to `helmet_webcam_y26s_pcq_a733.nb`, the name `run_stream.sh` looks for.

## Credits and licences

- Model and training: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), AGPL-3.0 or commercial licence. This also affects models trained with it, so check the terms before commercial use.
- Building-site training data: [Safety Helmet v4](https://universe.roboflow.com/helmet-tf/safety-helmet-4mhdt/dataset/4) on Roboflow, CC BY 4.0.
- NPU runtime and reference example: Allwinner AWNPU Model Zoo, not redistributed here.
