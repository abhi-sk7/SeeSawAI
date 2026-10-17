"""Download the two OCR models from OpenCV's official model zoo.

  py download_ocr_models.py

Fetches into models/:

  text_detection_en_ppocrv3_2023may.onnx   2.4 MB   finds *where* the text is (DB / PP-OCRv3)
  text_recognition_CRNN_EN_2021sep.onnx   33.8 MB   reads *what* each box says (CRNN + CTC)

Both run on OpenCV DNN on the CPU - no PyTorch, no Tesseract install, nothing else to set up.
After this, feature 16 (Text / OCR) turns on by itself: the Text tab on the web page and
POST /ocr start working, and a live camera can read signs and plates.

The download resumes by itself if the connection drops.
"""
from __future__ import annotations

import sys
from pathlib import Path

from cctv_ai.config import MODEL_DIR
from download_models import download

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
FILES = [
    ("text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx",
     "text_detection_en_ppocrv3_2023may.onnx", 1_000_000, "text detector (where the words are)"),
    ("text_recognition_crnn/text_recognition_CRNN_EN_2021sep.onnx",
     "text_recognition_CRNN_EN_2021sep.onnx", 20_000_000, "text recogniser (what they say)"),
]


def loads(path: Path) -> bool:
    """Can OpenCV actually read the file? Catches a truncated or HTML-error download."""
    import cv2
    try:
        cv2.dnn.readNetFromONNX(str(path))
        return True
    except Exception:
        return False


def fetch(remote: str, name: str, min_size: int, what: str) -> bool:
    dest = MODEL_DIR / name
    if dest.exists() and dest.stat().st_size >= min_size and loads(dest):
        print(f"already present: {name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    if dest.exists():
        print(f"{name} is damaged or incomplete, keeping its bytes to resume")
        dest.replace(dest.with_suffix(".part"))
    print(f"downloading {what}\n  {ZOO + remote}\n  -> {dest}")
    download(ZOO + remote, dest)
    if not loads(dest):
        dest.unlink(missing_ok=True)
        print(f"ERROR: {name} could not be parsed by OpenCV. Run the script again.")
        return False
    print(f"ok: {name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return True


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ok = all(fetch(*item) for item in FILES)
    if ok:
        print("\nBoth OCR models are ready. Restart the server; the Text tab works now.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
