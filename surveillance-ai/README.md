# Surveillance AI — modular video intelligence platform

One platform, eight independent AI modules, one camera feed. Each module has its own folder,
its own datasets, its own weights, its own version — and can be trained, replaced, fine-tuned
or switched off without touching any of the others.

```
camera → orchestrator → modules (person, vehicle, ppe, fire, crowd, face, fight, activity)
                     → tracker (stable ids for anything)
                     → search  ("how many people in red shirts?")
```

---

## The 8 modules

| # | module | folder | task | datasets | commercial |
|---|---|---|---|---|---|
| 1 | Person Detection | `ai/person_detection/` | detection | COCO + **CrowdHuman** | ❌ |
| 2 | Vehicle Detection | `ai/vehicle_detection/` | detection | COCO + UA-DETRAC | ❌ |
| 7 | PPE Detection | `ai/ppe_detection/` | detection | **SH17** + 2× Mendeley | ❌ / ✅ mixed |
| 6 | Fire / Smoke | `ai/fire_smoke_detection/` | detection | **FASDD** + FIgLib | ✅ FASDD alone |
| 10 | Crowd Counting | `ai/crowd_detection/` | density | **NWPU-Crowd** + JHU++ | ❌ |
| 12 | Face Detection | `ai/face_detection/` | detection | YuNet (pretrained) | ✅ |
| 5 | Violence / Fight | `ai/fight_detection/` | temporal | **RWF-2000** | ❌ |
| 13 | Activity & Fall | `ai/activity_fall_detection/` | pose | **CAUCAFall** + COCO-pose | ✅ |

Each folder holds `config.yaml` (datasets, classes, thresholds, training recipe) and
`module.py` (inference and whatever post-processing turns boxes into an answer). Nothing else.

### The 5 features that need no model

Restricted area, loitering, wrong direction, industrial safety and material movement are
**rules over tracked boxes plus a zone polygon**. No dataset, no training, no GPU. They read
`person` and `object` tracks from the tracker and apply geometry. Looking for a dataset for
them is wasted time.

---

## Multiple datasets per module

Every module merges several sources, because one dataset never covers your site. COCO is photos
taken at eye level; UA-DETRAC is cameras on poles. You want both.

```bash
py scripts/merge_datasets.py ppe            # merge everything in ppe/config.yaml
py scripts/merge_datasets.py ppe --commercial-only   # drop the non-commercial sources
py scripts/merge_datasets.py ppe --dry-run  # just show what it would do
```

The merge handles the four things that silently ruin a combined dataset:

| problem | what happens without the fix |
|---|---|
| **class ids differ** — SH17 calls helmet `14`, Mendeley calls it `0` | the model learns a helmet is sometimes a vest |
| **the same photo in two sets** | it lands in train *and* val; your mAP is a lie |
| **class imbalance** — 50,000 helmets, 400 gloves | gloves are never detected, overall score still looks fine |
| **licence contamination** | one non-commercial source makes the whole model non-commercial |

It prints a report before you train. Read it:

```
per class (boxes):
  helmet         48213
  safety-vest    31002
  gloves           417

WARNINGS:
  ! class imbalance 115:1 - 'gloves' has only 417 boxes and will be under-detected
  ! non-commercial sources used: sh17 - the trained weights inherit that restriction
```

---

## Fine-tuning any object

Two things, both after the first deployment, and both one command.

**Adapt a module to your site.** A few hundred of your own images beat eight thousand public
ones — but only as a *second stage* at a low learning rate. Merged into the public set they
just drown.

```bash
py scripts/finetune.py ppe --data data/raw/site_ppe
```

**Add an object nobody published a dataset for** — a forklift, a trolley, a specific machine:

```bash
py scripts/finetune.py person --data data/raw/forklift \
    --classes forklift --new-module forklift_detection
```

That scaffolds `ai/forklift_detection/` with its own `config.yaml`, its own class list and its
own weights, starting from the person model rather than from scratch. Forty labelled forklifts
goes further than you would expect, because the backbone already knows what shapes are.

---

## Tracking anything

The tracker does not know what it is tracking. Give it any module's output:

```python
tracker.track(detections, now)                      # everything
tracker.track(detections, now, labels={"bag"})      # only bags
orchestrator.track_only("forklift")                 # from the orchestrator
```

An id is what turns a detection into an event. Without one you can say "a person is in frame";
with one you can say "person #7 has been in the restricted zone for 40 seconds" — which is the
thing an operator acts on. Every timing rule depends on it.

Somebody who walks behind a pillar gets their **old id back** when they reappear within 2.5 s,
so the running total does not climb all afternoon with the same two people in the room.

Each track carries `speed()`, `agitation()` (movement that gets nowhere — a scuffle, not a
walk) and `dwell_radius()` (loitering), which is what the rule features read.

---

## Search

```python
from ai.common.search import ask
ask("how many people are wearing a red shirt?", result.searchable())
ask("red car kitne hai", rows)                      # Hinglish works
ask("how many people without helmet on camera 3", rows)
```

```
query text → parse() → StructuredQuery → validate() → run over real data → Answer
```

**The number is always counted, never generated.** A parser decides *what* to count; it never
decides *how many*. Every answer comes with `by_camera` and the exact items that produced it,
so it can be pointed at on screen. An unknown filter is refused, not guessed — that gate holds
whether the query came from the built-in parser or from a language model.

Understands: colours, states (running/fallen/loitering), PPE, camera, track id, and time —
`now`, `today`, `yesterday`, `at 5 pm`, `between 2 pm and 4 pm`, `last 7 days`. Time is
computed from a `now` you pass in, in the **camera's** timezone; using the server clock is the
classic way to make "today" mean the wrong day for half your sites.

---

## Client packages

```yaml
# configs/features.yaml
clients:
  acme_warehouse: {modules: [person, vehicle, fire_smoke, crowd]}
  buildco_site:   {modules: [person, ppe, fire_smoke, activity_fall]}
  metro_station:  {modules: [person, crowd, fight, activity_fall, face]}
```

Same codebase. A module not listed is never imported, never loaded, and costs nothing. Run
order is worked out from `depends_on`, so `ppe` always gets its person boxes without a second
person model running.

---

## Start here

```bash
pip install -r requirements.txt          # opencv, numpy, pyyaml. No torch
py scripts/status.py                     # what is installed, what needs training
py -m unittest discover -s tests -t .    # 34 tests, no camera and no model needed
```

### Run it now

The repo ships wired to the ready-made 80-class YOLOX model, so person and vehicle work before
you have trained anything:

```bash
py scripts/run_demo.py samples/videos/vtest_pedestrians.avi
py scripts/run_demo.py 0 --client buildco_site
py scripts/run_demo.py http://192.168.1.15:4747/video --track person
py scripts/run_demo.py clip.mp4 --headless --ask "how many people right now"
```

Modules with no weights are skipped with a note instead of stopping the run:

```
running  : person, vehicle, crowd, fight, activity_fall
skipped  : ppe, fire_smoke, face  (no weights - py scripts/train.py <module>)
```

### One model, two modules, one forward pass

person and vehicle both point at the same 80-class file. Running it twice per frame cost 3.1
seconds a frame on an old i3 — so the orchestrator passes a per-frame cache, the weights are
loaded once, the forward pass happens once, and each module filters the same raw output for its
own classes. Any two modules sharing a weights file get this automatically.

Measured on a 2012 i3, 60 frames of the pedestrian clip, with identical detections either way:

| | person | vehicle | 60 frames |
|---|---|---|---|
| before — two forward passes | 1548 ms | 1623 ms | 140.1 s (0.4 fps) |
| after — one, shared | 1378 ms | **1 ms** | **84.8 s (0.7 fps)** |

Vehicle drops to a millisecond because it no longer runs anything: it filters the output person
detection already computed. Same boxes, same counts, 1.65x the speed.

This is the same argument as "do not train twelve separate models": separation buys you
independent retraining and versioning, but it must not buy you twelve forward passes.

`status.py` on a fresh clone:

```
module           enabled  weights   commercial  datasets
person           yes      MISSING   NC          coco_person, crowdhuman, site_footage
...
run order: person -> vehicle -> ppe -> fire_smoke -> crowd -> face -> fight -> activity_fall
```

Then, per module: download its datasets → `merge_datasets.py` → `train.py` (on Colab, with a
GPU) → copy the `.onnx` into `models/`. The platform picks it up with no code change.

**Start with fire/smoke.** FASDD is 100,000 images under CC BY 4.0 — the one dataset here whose
weights you can sell outright, so it is the fastest path to something shippable.

---

## Two design decisions worth knowing about

**PPE violations are geometry, not a class.** Your alert fires on *absence* — "this worker has
no helmet" — but public PPE datasets label *presence*. Rather than hunting for a dataset with
`no-helmet` labels, the module detects people and PPE separately, then asks whether a helmet
box sits inside the top 30% of a person box. It works with every PPE dataset ever published,
gives you the person's track id for free, and when it is wrong you can see why.

**Crowd counting is not `len(boxes)`.** In a dense crowd the boxes overlap so heavily that NMS
merges neighbours and the count saturates — forty people read as twelve, and nothing looks
wrong in the logs. Under ~15 people the module counts boxes; above that it switches to a
density model. Either way the reading is a median over several frames.

---

## Licences — read this before shipping

Only three sources across the whole platform allow commercial use: **FASDD** (fire/smoke),
the **Mendeley PPE** sets, and **CAUCAFall**. Everything else — CrowdHuman, UA-DETRAC, SH17,
NWPU-Crowd, WIDER FACE, RWF-2000 — is research-only.

That does not block you. Training on them is fine; *selling the weights* is not. The path is
always the same, and it is why the feedback loop is not optional:

```
non-commercial dataset → prototype → deploy as a trial → collect site footage
                                   → fine-tune on it   → ship the fine-tuned weights
```

`py scripts/status.py` flags which modules are affected, and `config.commercial_safe()` is
checked in code so it cannot be forgotten.

---

## Layout

```
ai/
  common/              shared, written once
    detection.py       Detection, IoU, containment, NMS, box regions
    module.py          DetectionModule + ModuleConfig
    registry.py        which modules a client bought, in dependency order
    datasets.py        multi-dataset merge: remap, dedup, imbalance, licence
    yolo_runner.py     ONNX inference, shared by six modules
    tracking.py        stable ids for any object
    confirm.py         temporal confirmation — no single frame is ever an alert
    search.py          plain-English questions, counted not generated
  orchestrator.py      runs the enabled modules at their own frequencies
  <8 module folders>/  config.yaml + module.py

scripts/
  status.py            what is ready, what needs training, what is licence-restricted
  merge_datasets.py    build a module's training set from several sources
  train.py             train a module from its config
  finetune.py          adapt a module to your site, or scaffold a new object

configs/
  features.yaml        which modules each client gets
  models.yaml          model registry, device, performance profiles

data/raw/              downloaded datasets (gitignored)
data/merged/           built by merge_datasets.py
models/                .onnx weights
tests/                 34 tests
```
