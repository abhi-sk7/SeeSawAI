# Fire & Smoke Detection

A standalone fire detector. Nothing here imports anything from outside this folder, so when
the other detectors are ready you merge it by copying `fire/` across and calling
`build_detector()` — no untangling.

```
camera / phone / clip  →  detector  →  confirmation  →  alert + annotated video
                          ↑
            colour+flicker today, trained ONNX model when you have one
```

## What it uses, and why

| part | choice | why this one |
|---|---|---|
| dataset | **D-Fire** — 21,527 images, fire + smoke boxes | the only large free dataset with real camera footage *and* 9,838 no-fire images. Those negatives are what stop the model shouting at sunsets |
| model | **YOLOv8n → ONNX** | small enough for a CPU, exports cleanly to ONNX, best speed/accuracy at this size |
| training | **Google Colab free T4** | ~1.5 h at 416px. PyTorch does not run on this PC |
| local inference | **OpenCV DNN** (`cv2.dnn.readNetFromONNX`) | no torch, no ultralytics, no GPU. Just opencv + numpy |
| before the model exists | **colour + motion + flicker + persistence** | lets you test on the real camera today, and tells you what your camera's hard cases are — which is what you need to know *before* choosing training data |
| anti-false-alarm | **temporal confirmation** | the single most important part. See below |

### The part that actually matters

Fire detection's real problem is not accuracy, it is **false alarms**. Sunsets, hi-vis jackets,
headlights, heaters, a red car, a TV showing a fire. A system that cries wolf twice a day gets
switched off, and then it catches nothing.

No single frame is ever an alert here. Every region is tracked across frames, and it needs
**4 detections in the last 8 frames** before anybody is told. One bad frame changes nothing.
Two in a row change nothing. A real fire is confirmed in well under a second at 10 fps.

That layer is in `fire/confirm.py` and it works the same whether the boxes came from the model
or from the colour detector.

## Install

```bash
pip install -r requirements.txt
```

Two packages: `opencv-contrib-python` and `numpy`. That is the whole runtime.

```bash
py -m unittest discover -s tests -t .
```

29 tests, no camera and no model needed.

## Run it now (no model required)

```bash
py run.py 0                                  # webcam or DroidCam virtual camera
py run.py clips/fire_test.mp4                # a recorded clip
py run.py http://192.168.1.15:4747/video     # phone over Wi-Fi
py run.py "rtsp://user:pass@192.168.1.10:554/Streaming/Channels/102"
```

Press `q` to quit. Alerts print to the console and append to `alerts.log`.

| flag | what it does |
|---|---|
| `--detector cv` | force the colour detector even when a model is installed |
| `--detector onnx` | force the trained model |
| `--every 2` | detect on every 2nd frame — halves the CPU cost |
| `--strict` | 6 of 10 frames must agree instead of 4 of 8. Fewer false alarms |
| `--smoke` | also look for smoke (colour detector only — read the warning below) |
| `--record out.avi` | save the annotated video, for showing somebody what happened |
| `--headless` | no window, console only |
| `--conf 0.6` | raise the detector's own threshold |

### What you see on screen

- **amber box, "watching 2/4"** — something was detected and is being watched. Not an alert.
- **red box + red border** — confirmed. This is an alert.
- **"learning the scene..."** — the first ~6 frames, while the colour detector works out what
  "not moving" looks like in this view. Normal.

The amber stage is deliberately visible: it is how you tell "the detector saw nothing" from
"the detector saw something and decided against it".

## Train the real model

Open `train_colab.ipynb` in Google Colab, set the runtime to **T4 GPU**, and work down the
cells. You get `fire.onnx` and `fire.names`; drop both into `models/` and `run.py` picks them
up automatically.

The notebook checks the dataset before training, because the two mistakes that waste a whole
run are both visible in advance: a class order that does not match `fire.names`, and a dataset
with no negative images.

## Testing in real time — the order that works

1. **Record first, test later.** Phone clips, 20–30 seconds each: a lit candle or a small
   controlled fire, and then the hard negatives *from your actual installation site* — the
   sunset through that window, somebody in an orange jacket, headlights at night, a heater.
2. **Run the negatives first.** `py run.py clips/sunset.mp4`. It should raise nothing. If it
   does, you have learnt something about your site that no public dataset would have told you.
3. **Then run the positives.** Check how many frames it took to confirm.
4. **Only then point it at the live camera.** By that stage you already know its weaknesses.
5. Compare the two detectors on the *same* clips: `--detector cv` against `--detector onnx`.
   Keep whichever gives fewer false alarms on your camera. That is the only benchmark that
   counts.

Keep every clip that produces a false alarm. They become training negatives (images with an
empty `.txt` label file), and adding them is far more effective than raising a threshold.

## Tuning

Every number lives in `fire/config.py` and nothing else hard-codes one.

| problem | try, in this order |
|---|---|
| false alarms | `--strict` → raise `CONFIRM_HITS` → raise `CV_CONF` / `MODEL_CONF` → add negatives and retrain |
| misses a real fire | lower `CONFIRM_HITS` to 3 → lower `MODEL_CONF` to 0.25 → retrain at `imgsz=640` |
| too slow | `--every 2` → `MODEL_INPUT = 320` → `WORK_WIDTH = 240` |
| alerts repeat too often | raise `ALERT_COOLDOWN` |

## Smoke, honestly

Smoke is **off by default** in the colour detector (`DETECT_SMOKE = False`). "Grey, low-texture
and moving" describes smoke — and also wet tarmac, an overcast sky, a grey van, and the shadow
of a crowd. When you switch it on with `--smoke` it demands a large region whose texture has
dropped against the background, which is the one thing smoke genuinely does: it hides what is
behind it. It is still the weakest part.

For dependable smoke, train the model. D-Fire has smoke labels and a learned model handles it
far better than any colour rule.

## Limits

The colour detector will trigger on a flickering orange light, a welding arc, or a TV showing a
fire. It needs **video**, not a photo — flicker cannot be measured on a single frame. The
trained model works on single images.

This is a smoke-alarm-grade early warning, not a certified fire detection system. It should
sit alongside proper detectors, not replace them.

## Files

```
run.py                 the command line: camera / clip / RTSP → alerts
train_colab.ipynb      dataset check → train → export ONNX, on Colab's free GPU
fire/
  config.py            every threshold, one file
  detection.py         Detection, IoU, non-max suppression
  cv_detector.py       colour + motion + flicker + persistence. No model needed
  onnx_detector.py     the trained YOLO model via OpenCV DNN, and build_detector()
  confirm.py           tracks regions across frames; decides what becomes an alert
  pipeline.py          frame source (file/webcam/phone/RTSP) → detect → confirm → draw
models/                fire.onnx + fire.names go here
clips/                 your test videos
tests/                 29 tests, including the negative cases above
```

## Merging into the main system later

`fire/` has no outside imports. To fold it into the CCTV platform:

```python
from fire.onnx_detector import build_detector
from fire.confirm import Confirmer

detector, confirmer = build_detector("auto"), Confirmer()
for alert in confirmer.update(detector.detect(frame), now):
    ...
```

Keep `Confirmer` when you merge. Every detector in a multi-detection system needs that layer,
and it is the piece most people leave out.

## Measured on this PC (2012 i3, no GPU)

Colour detector, no model installed:

| clip | expected | alerts | speed |
|---|---|---|---|
| `positive_fire.avi` | ALERT | **2** | |
| `negative_jacket.avi` | silent | 0 | |
| `negative_extinguisher.avi` | silent | 0 | |
| `negative_sunset.avi` | silent | 0 | |
| `negative_headlights.avi` | silent | 0 | |
| real street footage, 200 frames | silent | 0 | **6.8 ms/frame, 102 fps** |
| real street pan | silent | 0 | |

6.8 ms per frame means it costs almost nothing — you can run it alongside the other detectors
without the camera falling behind. Reproduce it with:

```bash
py make_test_clips.py
py run.py clips/negative_sunset.avi --headless
py run.py clips/positive_fire.avi --headless
```
