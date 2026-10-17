# Real-time PPE detection on a CCTV camera

Feature 7 (`cctv_ai/features/f07_ppe.py`) ka poora setup: helmet / hi-vis vest / mask / gloves
missing hone par alert, live camera se, is machine ke CPU pe.

Do raste hain. Pehla aaj hi chal jaata hai, doosra deploy karne wala hai.

---

## 0. Pehle ye number dekh lo (sabse zaroori baat)

Is project ke CPU pe ek YOLO forward pass kitna time leta hai — maapa gaya, guess nahi:

| input size | ek detection | per second |
|---|---|---|
| 320 px | **324 ms** | ~3.1 |
| 416 px | 609 ms | ~1.6 |
| 640 px | **2098 ms** | ~0.5 |

Isse do cheezein seedhi nikalti hain, aur dono is setup ki buniyaad hain:

1. **640 px pe real-time nahi hoga.** 2 second per frame matlab ek aadmi helmet utaar ke chala
   jaayega aur alert baad me aayega. Export `416` ya `320` pe karna hai.
2. **Do model mat chalao.** COCO model (person ke liye) + PPE model = 4 second per frame. PPE
   dataset me `Person` class already hoti hai, to **ek hi model** person aur PPE dono deta hai.
   Code ab yahi karta hai (`custom_category` in `cctv_ai/detectors/yolo_onnx.py`): PPE model ke
   `Person` box ko category `person` milti hai, `machinery` ko `vehicle`, baaki sab `ppe`.
   Camera pe `"detector": "custom"` set karne se COCO ka pass bilkul band ho jaata hai.

---

## 1. Aaj hi chalu karo — model ke bina

`models/ppe.onnx` na ho to feature colour check pe chalta hai
(`cctv_ai/detectors/ppe_cv.py`). Isme imaandaari se:

- **hi-vis vest: solid hai.** Vest ka rang ek legal standard hai (EN ISO 20471) — fluorescent
  yellow-green ya orange, itni saturation pe jo workplace me kisi aur cheez me nahi hoti. Isliye
  colour se dhoondhna hack nahi hai, wahi cheez use kar rahe hain jiske liye vest banaya gaya hai.
- **helmet: kamzor hai.** Test ye hai ki "chehre ke upar ki patti ek hi bright rang ki hai" —
  blonde baal, halki cap ya bright scarf dhoka de sakte hain. Isliye ye `beta` hai.
- **gloves / mask / boots: bilkul nahi dikhenge.** Inke liye model chahiye.

```bash
py run_live.py 0 --camera site1
```

`cameras.json` me camera entry (PPE default off hai, kyunki "koi vest nahi pehna hai" site pe
violation hai aur office me normal baat):

```json
{
  "cameras": [
    {
      "camera_id": "site1",
      "source": 0,
      "every_n": 3,
      "width": 640,
      "rules": {
        "features": ["person", "ppe"],
        "ppe_required": ["vest"],
        "cooldown_seconds": 60
      }
    }
  ]
}
```

Colour path pe sirf `vest` maango — helmet ko yahan trust karne layak nahi hai.

---

## 2. Asli setup — Colab pe apna model train karo

Local machine pe torch chalta nahi (koi GPU nahi), to training Colab ke free GPU pe hogi.
Inference yahan OpenCV DNN se chalegi, torch ki zaroorat nahi.

### 2a. Dataset chuno — licence pehle dekho

| dataset | classes | licence | kab |
|---|---|---|---|
| **Mendeley PPE** ([zkzghjvpn2](https://data.mendeley.com/datasets/zkzghjvpn2/6)) | helmet, vest | **CC BY 4.0 — commercial OK** | company deployment ke liye yahi se shuru karo |
| **Mendeley 5-class** ([8vf7z6v5sb](https://data.mendeley.com/datasets/8vf7z6v5sb)) | helmet, vest, gloves, boots, goggles | **CC BY 4.0 — commercial OK** | zyada items chahiye to |
| Roboflow Universe — "construction site safety" | Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle | **har dataset ka apna** — page pe check karo | `NO-` classes + `Person` ek saath milte hain, isliye sabse seedha |
| [SH17](https://github.com/ahmadmughees/SH17dataset) | 17 classes, 8099 real industrial images | CC BY-NC-SA 4.0 — **non-commercial** | sirf prototype / accuracy benchmark, bechne wale product me nahi |

> Company ke liye: non-commercial dataset pe train kiya model bechna licence violation hai.
> Mendeley (CC BY 4.0) pe train karo, phir **apne site ke footage** pe fine-tune karo — 200-300
> labelled frames bhi public dataset se zyada farak laate hain, kyunki aapka camera angle,
> lighting aur helmet colour hi asli distribution hai.

### 2b. Colab cells

```python
!pip install -q ultralytics
```

```python
# Roboflow se YOLOv8 format me dataset download karo (data.yaml saath aata hai),
# ya Mendeley zip ko YOLO format me rakho: images/ + labels/ + data.yaml
from ultralytics import YOLO

model = YOLO("yolov8n.pt")          # n = nano. CPU deploy ke liye yahi.
model.train(
    data="/content/dataset/data.yaml",
    epochs=60,
    imgsz=640,                       # train bada, export chhota (neeche dekho)
    batch=16,
    patience=15,
    hsv_v=0.5, degrees=5, scale=0.5, fliplr=0.5,   # site lighting/angle variation
)
```

`yolov8n` hi lo, `s` ya `m` nahi — bade model is CPU pe 3-4x slow honge aur 640px ka number
upar table me dikh raha hai.

### 2c. Export — yahi step real-time decide karta hai

```python
# 416: accuracy aur speed ka balance. Ek camera ke liye yahi default rakho.
model.export(format="onnx", opset=12, imgsz=416, simplify=True)
```

```python
# 320: agar ek box pe 2-3 camera chala rahe ho, ya CPU already busy hai
model.export(format="onnx", opset=12, imgsz=320, simplify=True)
```

- `opset=12` + `simplify=True` — OpenCV DNN inhi se theek chalta hai.
- `half=True` **mat** karo; CPU pe FP16 ka fayda nahi, OpenCV me dikkat deta hai.
- Dono export kar lo, apne hi clip pe dono test karo (step 4), jo helmet miss na kare wo rakho.
  Helmet chhoti object hai — 320 pe door ke worker ka helmet gayab ho sakta hai.

### 2d. Teen files `models/` me copy karo

```
models/ppe.onnx     <- export kiya hua best.onnx, rename karke
models/ppe.names    <- data.yaml ki class list, usi order me, ek line me ek
models/ppe.json     <- optional tuning (neeche)
```

`models/ppe.names` — order **bilkul** `data.yaml` jaisa hona chahiye, warna model helmet ko vest
samjhega:

```
Hardhat
Mask
NO-Hardhat
NO-Mask
NO-Safety Vest
Person
Safety Cone
Safety Vest
machinery
vehicle
```

`models/ppe.json` — code badle bina tuning. Site pe yahi file chhedni padegi:

```json
{ "imgsz": 416, "conf": 0.40, "nms": 0.45 }
```

`imgsz` aam taur pe likhne ki zaroorat nahi — code ONNX file me se export size khud padh leta
hai (`onnx_imgsz`), aur na mile to blank frame feed karke pata kar leta hai. Likho tab jab
dynamic export kiya ho aur chhote size pe chalana ho.

---

## 3. Camera config — production entry

```json
{
  "cameras": [
    {
      "camera_id": "site1",
      "source": "rtsp://admin:pass@192.168.1.10:554/cam/realmonitor?channel=1&subtype=1",
      "detector": "custom",
      "every_n": 3,
      "width": 640,
      "rules": {
        "features": ["person", "ppe", "restricted_area", "industrial_safety", "human_activity"],
        "ppe_required": ["helmet", "vest"],
        "ppe_confirm_rounds": 2,
        "ppe_repeat_limit": 3,
        "cooldown_seconds": 60,
        "zones": []
      }
    }
  ]
}
```

| setting | kya karta hai |
|---|---|
| `"detector": "custom"` | **sirf** aapka `models/ppe.onnx` chalega, COCO ka doosra pass nahi. Real-time ki asli chaabi. Koi trained model na mile to saaf error deta hai, chup-chaap blank nahi rehta. |
| `ppe_required` | site kya mandatory karti hai. Model mask jaanta ho par site require na kare — mask box draw hoga, alert nahi. Dataset ke apne naam bhi chalenge (`"Hardhat"` = `"helmet"`). |
| `ppe_confirm_rounds` | itne round violation tikna chahiye alert se pehle. `null`/absent = rule khud decide kare: model ne khud `NO-Hardhat` kaha to 1 round, aur agar absence sirf andaaza hai to 3 round. |
| `ppe_repeat_limit` | ek worker ke itne violation ke baad alert `critical` ho jaata hai — "repeated safety violations" wala part. |
| `every_n` | detection har N-th frame. Live camera pe ye alag thread pe chalta hai, to video smooth rehti hai chahe detection 400 ms le. |

---

## 4. Chalao aur verify karo

```bash
py run_live.py samples/videos/your_site_clip.mp4 --camera site1 --detector custom
```

Pehle **recorded clip** pe chalao, live camera pe nahi — same clip pe same alerts aate hain, to
threshold tuning me guess nahi karna padta. Window ke header me `detect NNN ms` dikhta hai; wahi
aapka asli number hai.

API + web page:

```bash
py run_api.py
```

Alerts `alerts.jsonl` me likhe jaate hain aur `GET /alerts` pe milte hain.

### Alert kaisa dikhega

```
ALERT 2026-10-17 14:22:08 [high] ppe: Person #7 has no helmet (NO-Hardhat)
ALERT 2026-10-17 14:24:11 [high] ppe: Person #7 has no helmet (NO-Hardhat)
ALERT 2026-10-17 14:26:14 [critical] ppe: Person #7 has no helmet (NO-Hardhat) - 3rd violation
```

Video me box ke saath `person #7 {no helmet}` label aata hai.

---

## 5. Theek na chale to

| dikh raha hai | wajah aur fix |
|---|---|
| koi detection hi nahi, error bhi nahi | `ppe.names` ki line count model ki class count se match nahi kar rahi. `data.yaml` se dobara copy karo. |
| sab kuch slow, `detect 2000 ms` | 640 px pe chal raha hai. 416 ya 320 pe export karo, ya `models/ppe.json` me `imgsz` set karo. |
| `detector='custom' runs only the models you trained` | `models/ppe.onnx` ya `models/ppe.names` missing hai. Dono chahiye. |
| door ke worker miss ho rahe hain | `ppe.json` me `conf` ko `0.25` karo; `width` 960 karo (par speed dekho). |
| peeli bag ko helmet bata raha hai | `conf` `0.5` karo; apne footage pe fine-tune karo. |
| helmet pehna hai par "no helmet" aa raha hai | camera top-down hai? Helmet box person box ke top 35% me aana chahiye (`ITEM_REGION` in `f07_ppe.py`). Angle aisa ho to wo fraction badhao. |
| alert ki baadh aa gayi | `cooldown_seconds` badhao (per worker per minute already 60s hai), `ppe_confirm_rounds` 3 karo, aur `ppe_required` me sirf jo mandatory hai wahi rakho. |
| person count 0 dikh raha hai `detector: custom` pe | aapke dataset me `Person` class nahi hai. Ya aisa dataset lo jisme ho, ya `"detector": "auto"` karo (dheema hoga). |

---

## 6. "AI Safety Guardian" ke baaki 4 points — already bane hue hain

| chahiye tha | kahan hai | model chahiye? |
|---|---|---|
| Helmet / vest missing | f07 — ye guide | haan |
| Restricted zone me entry | `f03_restricted_area.py` + `py draw_zones.py` | **nahi** — person box + polygon |
| Person ka girna (fall) | `f13_human_activity.py` (`fall_seconds`) | **nahi** — box ka shape + time |
| Smoke / fire ke visual signs | `f06_fire_smoke.py` + `detectors/fire_smoke_cv.py` | **nahi** (model optional: `models/fire_smoke.onnx`) |
| Repeated violations ke alerts | f07 ka `ppe_repeat_limit` → `critical` | — |

Zone wale features ke liye dataset dhoondhna waqt ki barbaadi hai — wo geometry hai, training
nahi. Ek hi camera entry me sab on kar sakte ho:

```json
"features": ["person", "ppe", "restricted_area", "industrial_safety", "human_activity", "fire_smoke"]
```

Inme se sirf `ppe` aur `fire_smoke` pixels dekhte hain; baaki already bane boxes padhte hain, to
CPU pe lagbhag free hain.

---

## Code kahan hai

```
cctv_ai/features/f07_ppe.py        rule: PPE box -> worker association, required items, repeats
cctv_ai/detectors/ppe_cv.py        colour check, jab tak model nahi hai
cctv_ai/detectors/yolo_onnx.py     ONNX model chalana, auto input size, person/vehicle mapping
cctv_ai/detectors/__init__.py      build_detectors, "custom" mode
cctv_ai/camera_config.py           ppe_required / ppe_confirm_rounds / ppe_repeat_limit
tests/test_ppe.py                  colour path
tests/test_ppe_model.py            model path: association, required items, repeats, sizes
```
