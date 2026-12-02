# Surveillance AI

Real-time CCTV monitoring on top of OpenCV. One pipeline handles a video file, a phone camera
(DroidCam / IP Webcam) or an RTSP CCTV camera:

```
frame source -> detectors -> tracker (stable ids) -> the 15 feature rules -> alerts -> annotated stream
```

No PyTorch is needed for anything that runs here, so it works on a plain CPU.

---

## Which file does which detection

Every feature has **one file**, named after its number and its key. Open that file and you have
the whole feature: what it is, what it needs, and the rule that decides when it alerts.

| # | Feature | File | Who finds the objects | Status |
|---|---|---|---|---|
| 1 | Person Detection | [`cctv_ai/features/f01_person.py`](cctv_ai/features/f01_person.py) | `detectors/person_hog.py` or `detectors/yolo_onnx.py` | works |
| 2 | Vehicle Detection | [`cctv_ai/features/f02_vehicle.py`](cctv_ai/features/f02_vehicle.py) | `detectors/yolo_onnx.py` | needs the object model |
| 3 | Restricted Area Entry | [`cctv_ai/features/f03_restricted_area.py`](cctv_ai/features/f03_restricted_area.py) | rule on person boxes + a `restricted` zone | works |
| 4 | Loitering Detection | [`cctv_ai/features/f04_loitering.py`](cctv_ai/features/f04_loitering.py) | rule on track history | works |
| 5 | Fight / Aggression | [`cctv_ai/features/f05_fight.py`](cctv_ai/features/f05_fight.py) | rule: two close people, both agitated | **beta**, off by default |
| 6 | Fire / Smoke Detection | [`cctv_ai/features/f06_fire_smoke.py`](cctv_ai/features/f06_fire_smoke.py) | `detectors/fire_smoke_cv.py` (built in), or a trained model | works, **beta** without a model |
| 7 | PPE Detection | [`cctv_ai/features/f07_ppe.py`](cctv_ai/features/f07_ppe.py) | `models/ppe.onnx` you train | needs a model |
| 8 | Wrong Direction | [`cctv_ai/features/f08_wrong_direction.py`](cctv_ai/features/f08_wrong_direction.py) | rule on track displacement | works |
| 9 | Object left behind / taken | [`cctv_ai/features/f09_object_left_taken.py`](cctv_ai/features/f09_object_left_taken.py) | `detectors/yolo_onnx.py` + timing rule | needs the object model |
| 10 | Crowd Detection | [`cctv_ai/features/f10_crowd.py`](cctv_ai/features/f10_crowd.py) | rule counting person tracks | works |
| 11 | Industrial Safety | [`cctv_ai/features/f11_industrial_safety.py`](cctv_ai/features/f11_industrial_safety.py) | rule on person boxes + a `danger` zone | works |
| 12 | Face / Identity Access | [`cctv_ai/features/f12_face_access.py`](cctv_ai/features/f12_face_access.py) | `detectors/face_yunet.py` | detection + count; recognition still to come |
| 13 | Human Activity | [`cctv_ai/features/f13_human_activity.py`](cctv_ai/features/f13_human_activity.py) | rule: standing / walking / running / fallen | **beta**, off by default |
| 14 | Material Movement | [`cctv_ai/features/f14_material_movement.py`](cctv_ai/features/f14_material_movement.py) | rule on object boxes + a `material` zone | **beta**, off by default |
| 15 | Gun / Knife Detection | [`cctv_ai/features/f15_weapon.py`](cctv_ai/features/f15_weapon.py) | `detectors/yolo_onnx.py` (knife) + `models/weapon.onnx` (guns) | knives work, guns need a model |
| 16 | Text / OCR | [`cctv_ai/features/f16_text_ocr.py`](cctv_ai/features/f16_text_ocr.py) | `detectors/text_ocr.py` (two OpenCV zoo models) | works after `py download_ocr_models.py` |

**beta** means it is a heuristic rather than a trained model: it works, but expect some false
alarms, so it stays off until you switch it on. **needs a model** means the code is finished and
waiting for a file in `models/` - see [Train your own detector](#train-your-own-detector-guns-ppe-fire).

To add a sixteenth feature, write `cctv_ai/features/f16_<key>.py` with one `Feature` subclass and
add it to `REGISTRY` in `cctv_ai/features/__init__.py`. The catalogue, the API, the web page
toggles and the rule engine all read that one list.

---

## The rest of the code

```
cctv_ai/
  features/            THE 15 FEATURES, one file each (table above)
    base.py            what a feature looks like: Feature, RuleContext, Finding, ZoneDwell
    __init__.py        the registry, the catalogue, and the on/off switches
  detectors/           "what is in this frame" - one file per technique
    base.py            Detection (one box), IoU, non-max suppression
    person_hog.py      HOG + SVM people detector. No model file, runs anywhere, people only
    face_yunet.py      YuNet face detector, 227 KB, five landmarks, downloads itself once
    yolo_onnx.py       80-class COCO object model, and any model you train yourself
    fire_smoke_cv.py   fire and smoke from colour, motion, flicker and persistence
    text_ocr.py        OCR: finds each line of text and reads it (two OpenCV zoo models)
  tracking.py          gives each object a stable id across frames, and keeps its history
  rule_engine.py       runs the switched-on feature rules and raises the alerts
  pipeline.py          one camera end to end: frames -> detect -> track -> rules -> picture
  frame_source.py      webcam index, video file, phone stream or RTSP, behind one class
  zones.py             zone polygons (restricted, danger, loiter, crowd, material)
  camera_config.py     one camera's settings: zones, limits, which features are on
  alerts.py            Alert and AlertManager (cooldown, history, log file, subscribers)
  config.py            paths and the few global defaults
  api.py               the FastAPI server: every HTTP endpoint
  auth.py              API keys
  legacy_detector.py   the first single-image detector, kept for the four original endpoints
  vision_qa.py         ask Gemini and Grok a question about a picture
  static/index.html    the web page

run_api.py             start the web server
run_live.py            run one camera or clip in a desktop window
draw_zones.py          draw zones and the allowed direction on the real camera view
demo_camera.py         a fake camera: replays a clip as an MJPEG stream for testing
download_models.py     fetch the 80-class object model
download_ocr_models.py fetch the two text models for feature 16
connect_droidcam.py    find the phone (client or app) and start a camera on it
download_samples.py    fetch sample photos and a pedestrian test clip
make_demo_videos.py    build two demo clips from photos on this PC
make_api_key.py        create an API key
train_yolo.py          training helper for custom models
cameras.json           your cameras, their zones, limits and features
.env                   API keys for the question box (copy .env.example, gitignored)
tests/                 208 tests, on synthetic and sample footage - no camera and no API key needed
                       (the OCR tests skip themselves when the text models are not installed)
```

If you are looking for something that used to be elsewhere:

| was | is now |
|---|---|
| `cctv_ai/rules.py` | split into `zones.py`, `camera_config.py`, `alerts.py`, `rule_engine.py` and the 15 feature files |
| `cctv_ai/worker.py` | `pipeline.py` (the worker) + `frame_source.py` (the reader) |
| `cctv_ai/features.py` | the `cctv_ai/features/` package, one file per feature |
| `cctv_ai/detector.py` | `cctv_ai/legacy_detector.py` (not part of the live path) |
| `cctv_ai/detectors/person.py`, `face.py` | `person_hog.py`, `face_yunet.py` |
| 12 empty `detectors/*.py` stubs | deleted; those features are rules, and live in `features/` |
| `live.py` | `run_live.py` |

---

## Setup

```bash
pip install -r requirements.txt
```

Run the tests (synthetic and sample footage, no camera needed):

```bash
py -m unittest discover -s tests -t .
```

## Run live

```bash
py run_live.py samples/videos/vtest_pedestrians.avi
py run_live.py 0 --camera cam1
py run_live.py "rtsp://admin:pass@192.168.1.10:554/cam/realmonitor?channel=1&subtype=1" --camera cam1
```

Press `q` to quit. Alerts print to the console and append to `alerts.jsonl`.
Useful flags: `--every 3` (detect less often), `--width 480` (smaller = faster),
`--record out.avi`, `--headless`, `--faces`.

Camera sources:

- DroidCam, either way round. The desktop client makes a *virtual webcam*, so the source is a
  plain index (`0`, `1`); the phone app on its own serves `http://<phone-ip>:4747/video`. Don't
  type an IP by hand - `py connect_droidcam.py` finds whichever one is live and starts the
  camera for you, and `--watch` waits until you open the app:

  ```bash
  py connect_droidcam.py --watch --features person,face_access
  ```

  It only scans this PC's own subnet, so the phone has to be on the same WiFi - not mobile
  data, not a guest network. That is nearly always why nothing is found.
- IP Webcam app: `http://<phone-ip>:8080/video`
- Hikvision: `rtsp://user:pass@<ip>:554/Streaming/Channels/102` (102 = sub stream, lighter)
- CP Plus / Dahua: `rtsp://user:pass@<ip>:554/cam/realmonitor?channel=1&subtype=1`
- Generic ONVIF NVR: check the camera's web page for its RTSP path

Use the sub stream (lower resolution) of a CCTV camera. RTSP is opened over TCP and
reconnects automatically if the stream drops.

## Counting people

The number on the video and in `GET /cameras/{id}` is worked out in three steps, and each step
exists to fix a way the count used to go wrong:

- **stable ids** - `tracking.py` matches boxes between frames, so the same person keeps id #4.
- **re-identification** - somebody who disappears behind a pillar and comes back within
  2.5 seconds gets their *old* id back instead of a new one. Without this the running total
  climbed all afternoon with the same two people in the room.
- **smoothing** - "people now" is the median of the last five rounds of detection, so one round
  that misses somebody, or splits one person into two boxes, does not change the number. A person
  who genuinely walks in is counted within two rounds.

What you get: `people` (in view now), `people_max` (most at once) and `seen.person`
(distinct people since the camera started). The same three numbers are the tiles under the
live stream on the web page.

## Real-time streaming

Detection is the slow part - the 80-class model needs about a second per frame on an old
i3. So for **live cameras it runs on its own thread**: the main loop keeps grabbing, drawing and
streaming frames at full speed while detection chews on the newest frame it was handed. The
picture stays smooth and current; boxes are from the last finished detection, and the header
shows exactly how long that takes. Uploaded videos keep detecting inline, so the same clip
always gives the same alerts at the same times.

Other things that keep it real time:

- the camera reader keeps only the newest frame and drops the rest, so lag never builds up
- the MJPEG stream waits for each frame instead of polling a timer
- `GET /cameras/{id}/stream?scale=0.5&quality=70&fps=12` shrinks the picture for a phone;
  the **stream quality** box above the live view sets it for you
- `every_n` becomes a rate limit on live cameras (with `every_n=2` on a 15 fps camera,
  at most about 7 detections a second, fewer if the CPU cannot keep up)

On a 2012 i3 with the YOLOX model this gives roughly **9 fps of video with 1.1 s detections**.
With `detector=hog` detection drops to about 60 ms at 480 px and everything is faster.

## Fire and smoke detection

Fire works with **no model file at all**. `detectors/fire_smoke_cv.py` needs four signals to
agree, and each one rejects a specific thing that fools a naive colour detector:

1. **colour** - red clearly over green, green over blue, bright, checked in RGB and YCrCb
2. **movement** - measured against a running average of the scene; rejects a brick wall, a
   parked van, a fire extinguisher, a sunset through a window
3. **flicker** - the colour mask at a pixel must pulse on and off; rejects a person in a
   hi-vis jacket walking past
4. **persistence in one place** - flicker is accumulated per pixel into a map that decays every
   frame, so a fire keeps exciting the same pixels while a red car driving through fades away

On the three sample clips in `samples/videos/` (pedestrians, a street pan, two people) this
raises **no alerts at all**, and on synthetic flames it fires with 0.8 confidence. Feature 6 adds
one more safety net: a region must survive three rounds of detection before it alerts.

Smoke is harder - grey, low-texture, moving describes smoke and also describes wet tarmac, a
grey van and the shadow of a crowd - so smoke is **off by default** in the built-in detector.
For dependable smoke, train `models/fire_smoke.onnx` (below); the feature then reports
"available" instead of "beta" and uses the model.

It is a smoke-alarm-grade first warning, not a certified fire detector. A flickering orange
light, a welding arc or a television showing a fire will still set it off.

## Ask a question about a picture (Gemini + Grok)

The object model knows 80 nouns and nothing else. It can say "four people, one car"; it cannot
say *which* person is wearing a red shirt, who is sitting on the car, or who is carrying a bag.
Those are attribute questions, and a vision-language model answers them.

There is a search box under the Result panel on the **Image** tab:

    how many people are wearing a red shirt?
    is anyone sitting on the red car?
    is the man near the gate carrying a bag?

Both models are asked at once and shown side by side. When their counts match you get one
headline number; when they disagree the page says so, which is the useful signal - go and look
at the picture yourself. The local detector runs first and its boxes are sent as context, so
the model has a counted list to reconcile with instead of guessing (ticking off "send the boxes
as context" turns that off).

Set it up by copying `.env.example` to `.env` and filling in two keys:

```
GEMINI_API_KEY=...     # https://aistudio.google.com/apikey
XAI_API_KEY=...        # https://console.x.ai
```

Restart the server. With no keys the box says so and everything else works exactly as before.
If a provider renames a model, set `GEMINI_MODEL` or `GROK_MODEL` in the same file - no code
change needed.

From the API, on an upload or on a live camera's current frame:

```bash
curl -F "file=@street.jpg" "http://localhost:8000/ask?question=how+many+people+in+red+shirts"
curl -X POST "http://localhost:8000/ask?question=is+anyone+at+the+gate&camera_id=cam1"
```

**The picture leaves this machine.** It is uploaded to Google and to xAI when, and only when,
you press ask. Nothing is sent while you are just browsing. Do not point this at a camera whose
footage may not go to a third party.

## Confidence and what the slider really does

The slider on the Image tab can only hide what the detector already reported - it cannot bring
back a box the detector dropped. The detector used to filter at 0.35 internally, so a motorbike
at 25% was invisible wherever you put the slider. The page now asks for everything down to 0.10
and filters client-side, so the slider works over its whole range.

On a dense traffic photo that is the difference between 4 and 7 vehicles found. Note that YOLOX
still misses small distant vehicles even at 0.10; for far-away traffic you want a larger model
(`yolov8s.onnx` or `yolov8m.onnx`, exported the same way) rather than a lower threshold.

## Text / OCR - reading signs and plates

The **Text / OCR** tab reads whatever text is in a picture: a gate sign, a number plate, a
crate label, a notice board, a machine's display. Drop an image in, or pick a running camera
and press "read frame" to read what it is looking at right now.

Two models from OpenCV's zoo do it, on the CPU, with no Tesseract install and no PyTorch:

```bash
py download_ocr_models.py          # about 36 MB, once
```

| | file | size | job |
|---|---|---|---|
| detection | `text_detection_en_ppocrv3_2023may.onnx` | 2.4 MB | finds *where* each line of text is |
| recognition | `text_recognition_CRNN_EN_2021sep.onnx` | 33.8 MB | reads *what* it says |

A detector that finds boxes cannot read, and a reader needs a tight, straightened crop of one
line. So each detected region comes back as a quadrilateral, is warped flat - which is what
makes angled text on a tilted plate readable - and the reader runs on that little image. The
words are then sorted back into reading order and joined into lines.

**Read this before you trust the output.** The English CRNN model's alphabet is 36 characters,
`0-9` and `a-z`. That means:

- no capitals: "Gate 4" comes back as `gate4`
- no punctuation at all
- spaces *inside* one detected line are lost, because the detector finds whole lines and the
  alphabet has no space character. Separate lines stay separate.
- text under about 12 px tall reads back as noise; use a bigger "read at" size, or get closer

So `MH-12 AB 1234` reads as `mh12ab1234`, which is fine for matching, and a paragraph of prose
is not what this is for. For capitals, punctuation or another script, drop a different
recognition model and charset into `TextOcrDetector` - both are constructor arguments.

Two test pictures ship in `samples/text/`.

### On a live camera

Feature 16 is **off by default** (every word costs a network pass), so name it:

```json
{ "camera_id": "gate", "source": "rtsp://...",
  "features": ["person", "vehicle", "text_ocr"],
  "rules": { "watch_text": ["mh12ab1234", "no entry", "danger"] } }
```

Every word in view becomes a detection, drawn on the stream and tracked like anything else.
`watch_text` is the useful part: an alert fires when the camera reads one of those words, which
is how you get "the truck with plate MH12 is at the gate" without training anything. Matching
ignores case, spaces and punctuation, and a word has to survive two rounds of detection before
it alerts, so one misread stays quiet.

From the API:

```bash
curl -F "file=@sign.jpg" http://localhost:8000/ocr
curl -X POST "http://localhost:8000/ocr?camera_id=gate"
curl http://localhost:8000/ocr/status          # are the models installed?
```

`/ocr` returns the whole thing as one string, the lines in reading order, and a box per word.

## Define zones and direction

Zones live in `cameras.json` as normalised 0..1 polygons, so they survive a resolution
change. Draw them on the real camera view instead of typing numbers:

```bash
py draw_zones.py 0 --camera cam1 --name gate --kind restricted
py draw_zones.py 0 --camera cam1 --name press --kind danger
py draw_zones.py 0 --camera cam1 --name loading_bay --kind material
py draw_zones.py 0 --camera cam1 --kind direction
```

Left click adds points, right click undoes, Enter saves.

| zone kind | used by |
|---|---|
| `restricted` | f03 Restricted Area Entry |
| `danger` | f11 Industrial Safety |
| `loiter` | f04 Loitering (without one, loitering is measured anywhere in the frame) |
| `crowd` | f10 Crowd (without one, the whole frame is counted) |
| `material` | f14 Material Movement |

Per-camera limits in `cameras.json`: `loiter_seconds`, `loiter_radius`, `crowd_limit`,
`crowd_min_hits`, `cooldown_seconds`, `direction`, `object_left_seconds`,
`object_near_person`, `fight_seconds`, `fight_sensitivity`, `run_speed`, `fall_seconds`.

## API

```bash
py run_api.py
```

- `POST /cameras` with `{"camera_id": "cam1", "source": "rtsp://...", "rules": {...}}` starts a camera
- `POST /cameras/load?path=cameras.json` starts every camera in the config
- `GET /cameras`, `GET /cameras/{id}` status, counts, tracks, fps, detection time
- `GET /cameras/{id}/stream?fps=12&scale=0.5&quality=70` MJPEG stream (put it in an `<img>` tag)
- `GET /cameras/{id}/snapshot?scale=0.5` one JPEG
- `GET /alerts`, `GET /cameras/{id}/alerts` recent alerts, newest first
- `GET /cameras/{id}/summary` totals for a finished or running job
- `GET /features` the 15 features with their live status **and the file that implements each one**
- `POST /ask?question=...` ask Gemini and Grok about an upload or a camera frame
- `GET /ask/providers` which vision models have a key configured
- `POST /ocr` read the text in an upload or a camera frame
- `GET /ocr/status` are the two text models installed
- `PATCH /cameras/{id}/features` switch features on and off while it runs
- `POST /detect-image?conf=0.1` one uploaded photo
- `POST /videos` upload a clip and analyse it like a camera
- `DELETE /cameras/{id}` stops a camera
- `POST /detect`, `/detect-people`, `/detect-faces`, `/alerts` older single-image endpoints

## Web page

`http://localhost:8000/` is a small page served by the API:

- **Image**: drop an image or click a sample, boxes are drawn on it, hover a box or a list
  entry to see the object and its confidence, slide the confidence filter down to 0.10 to see
  the faint ones. Underneath, the question box asks Gemini and Grok about the picture.
- **Video**: upload or pick a clip, watch it run with boxes and alerts, download the
  annotated copy.
- **Live cameras**: start a camera, watch the stream, the people/vehicle counter tiles and the
  alert feed. The stream quality box trades picture size for smoothness on a phone.
- **Text / OCR**: drop a picture with text in it, or read a live camera's current frame. The
  words are boxed on the image and written out as plain text you can copy.

Hover any feature chip to see **which file implements it** and which detector it uses.

## Feature switches

All 15 features are listed by `GET /features`. Switch on only the ones you need; everything
else stays silent and costs no CPU:

- on the web page: click the chips in the "What to detect" panel
- in `cameras.json`: `"features": ["person", "restricted_area", "crowd"]`
- when starting a camera: `POST /cameras` with `"features": [...]`
- while a camera runs: `PATCH /cameras/{id}/features` with `{"features": [...]}`

Keys: `person`, `vehicle`, `restricted_area`, `loitering`, `fight`, `fire_smoke`, `ppe`,
`wrong_direction`, `object_left_taken`, `crowd`, `industrial_safety`, `face_access`,
`human_activity`, `material_movement`, `weapon`, `text_ocr`.

A camera that lists no features runs the 11 that are on by default. The four left off are
`fight`, `human_activity` and `material_movement` (beta heuristics) and `face_access`
(it downloads a model on first use). Name them explicitly to switch them on.

## Analyse an uploaded video

The **Video** tab (or `POST /videos`) treats a clip like a camera: it plays through the
pipeline with the chosen features and optional zones from `cameras.json`, shows the annotated
stream while it runs, lists the alerts, gives a summary (people seen, alerts by type) and an
annotated `.avi` to download. Uploads live in `uploads/` and are deleted when the job is removed.

## 80-class object detection (YOLO ONNX)

Out of the box the detector finds people only. To recognise 80 COCO object types (car,
truck, bus, motorcycle, backpack, handbag, laptop, cell phone, knife, ...) you need one model
file in `models/`. Either download the ready-made one from OpenCV's model zoo:

```bash
py download_models.py
```

or export YOLOv8n on Google Colab (or any machine where ultralytics works) and copy
`yolov8n.onnx` into `models/`:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx opset=12 imgsz=640
```

The API, `run_live.py` and the web page switch to it automatically. Live cameras track only the
classes worth tracking on CCTV; the image page shows every class. YOLOX is the more accurate of
the two but slower on a small CPU (about a second per frame). Choose per use with the
`detector` option (`auto`, `hog` = fast people-only, `yolo` = object model): the select box in
the page header, `--detector` on `run_live.py`, `"detector"` in `cameras.json`, or the
`detector` field on `POST /cameras`, `POST /videos` and `POST /detect-image`. On a weak PC run
live cameras with `hog`, and use `yolo` for images and uploaded videos.

## Train your own detector (guns, PPE, fire)

Knives are already covered: "knife" is one of the 80 classes, and feature 15 raises a critical
alert for every knife seen. Guns, PPE and a proper fire/smoke model are not among the 80
classes, so each needs a model trained on its own dataset. `colab/train_custom_detector.ipynb`
does the whole job on Colab's free GPU: pick a dataset on Roboflow Universe, run the cells,
download two files.

The plumbing is ready: any `models/<name>.onnx` with a `models/<name>.names` file (one class
per line) is loaded automatically, its detections get the category `<name>`, and the matching
feature switches on.

| name | which feature | alert | dataset to look for |
|---|---|---|---|
| `weapon` | 15 | every detection, critical | "gun detection", "weapon detection" |
| `fire_smoke` | 6 | every confirmed region, critical | "fire and smoke detection" |
| `ppe` | 7 | the required items a worker is not wearing | "hard hat", "PPE detection" |

**PPE has its own guide: [PPE_SETUP.md](PPE_SETUP.md)** - which dataset (and its licence), the
Colab cells, and the two settings that decide whether it runs in real time. The short version:
export at 416 or 320 rather than 640, because one 640px pass on a 2-core CPU is about two
seconds, and set `"detector": "custom"` on the camera so the 80-class COCO model is not run as
well. A PPE dataset labels the workers too, so one model covers `person` and PPE together.

Recipe on Google Colab (free GPU), once per model:

```bash
pip install ultralytics roboflow
# download the dataset in "YOLOv8" format from Roboflow Universe, it comes with data.yaml
yolo train model=yolov8n.pt data=/content/<dataset>/data.yaml epochs=50 imgsz=640
yolo export model=runs/detect/train/weights/best.pt format=onnx opset=12 imgsz=640
```

Copy `best.onnx` to `models/weapon.onnx` (or `fire_smoke.onnx`, `ppe.onnx`) and write the
class names from `data.yaml`, in order, into `models/weapon.names`. Restart the server.

## Sample images by category

The sample strip groups images by what they contain. Sources, in order:

- `samples/<category>/*.jpg`: your own test images, the folder name is the category
- any YOLO dataset under `datasets/` (`images/` next to `labels/`): categories come from the labels
- the two photos shipped with the ultralytics package

`py download_samples.py` adds coco128, 128 labelled COCO photos covering people, vehicles,
animals, bags, food, electronics and more (about 7 MB).

## Sample videos

The Video tab also has a strip of clips that are analysed in place, no upload needed. Sources:

- `samples/videos/*.mp4|avi|mov|mkv`: your own clips
- `py make_demo_videos.py`: two demo clips built from the photos on this PC
- `py download_samples.py --videos`: OpenCV's classic pedestrian test video (about 8 MB),
  people walking in several directions, ideal for tracking, loitering, crowd and
  wrong-direction tests

## How to test before the real camera

1. Replay a clip as if it were a live camera, so the whole live path is exercised:

   ```bash
   py demo_camera.py --video samples/videos/vtest_pedestrians.avi
   ```

   then start a camera on `http://127.0.0.1:8765/video` from the Live tab, and watch the
   counter and the alerts.
2. Record short phone clips, one per scenario: normal walking, standing still in a corner,
   walking into a taped-off area, four people together, walking the wrong way.
3. Run `py run_live.py clips/<name>.mp4` and check boxes and ids visually.
4. Draw the zones for that view, run again, and check that the expected alert fires and the
   normal clip stays silent. Tune limits in `cameras.json`.
5. Then point `run_live.py` at the DroidCam virtual webcam index, then at the RTSP camera.

## Share the API with developers

Create one key per developer or app. Keys live in `api_keys.txt` (ignored by git) and the
running server picks them up at once; delete a line to revoke a key.

```bash
py make_api_key.py --label frontend-team
```

While no key exists the API is open. Once any key exists, every endpoint except `/health`
and `/docs` needs the key in the `X-API-Key` header, or as `?api_key=...` on the stream and
snapshot URLs used inside `<img>` tags.

Start the server so other machines on the network can reach it, then share
`http://<your-pc-ip>:8000/docs`, which has an Authorize button and live examples:

```bash
py -m uvicorn cctv_ai.api:app --host 0.0.0.0 --port 8000
```

```bash
curl -H "X-API-Key: THE_KEY" http://192.168.1.20:8000/alerts
```

```html
<img src="http://192.168.1.20:8000/cameras/cam1/stream?api_key=THE_KEY&scale=0.5">
```

Notes: Windows Firewall must allow inbound TCP 8000 (it asks on the first start). For
developers outside your network use a tunnel such as ngrok or cloudflared, or deploy the same
command on a Linux server. Web apps on other origins work because CORS is enabled; restrict it
with `CCTV_CORS_ORIGINS="https://app.example.com"`. Keys can also be given by environment
variable: `CCTV_API_KEYS="key1,key2"`.

## What to build next

1. **The object model** (`py download_models.py`) - it unlocks features 2, 9 and 14 and makes
   person detection far more accurate than HOG.
2. **Face recognition for feature 12.** Faces are found today but not identified. The drop-in
   option is OpenCV's SFace (`face_recognition_sface_2021dec.onnx` from the opencv_zoo repo)
   plus a folder of enrolment photos. Note that storing and matching faces is regulated in most
   places: post a notice, keep the photos local, and set a retention limit.
3. **Trained models for PPE and fire/smoke**, which turn features 6 and 7 from beta and
   "needs model" into fully supported.
4. **Replace the beta heuristics (5 and 13) with a real action model.** Fight and activity are
   currently geometry: pose estimation (MoveNet) or an action model over a clip of frames would
   make them dependable rather than indicative.
