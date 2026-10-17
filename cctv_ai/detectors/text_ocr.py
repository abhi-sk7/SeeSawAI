"""Reading text out of a frame: OCR with OpenCV DNN. No Tesseract, no PyTorch.

Two models do two different jobs, and both come from OpenCV's model zoo
(`py download_ocr_models.py` fetches them):

  models/text_detection_en_ppocrv3_2023may.onnx    2.4 MB   *where* the words are (DB / PP-OCRv3)
  models/text_recognition_CRNN_EN_2021sep.onnx    33.8 MB   *what* each one says (CRNN + CTC)

Why two: a detector that finds boxes cannot read, and a reader that reads needs a tight,
straightened crop of one word. So the detector returns a quadrilateral per word, each quad is
warped flat (which is what makes angled text on a sign or a plate readable), and the reader is
run on that little image.

What comes out is a Detection per word with category "text", the word itself as `class_name`,
and the quad and the detector/reader scores in `metadata`. `read_text()` on top of that sorts
the words back into reading order and joins them into lines, which is the bit you actually
want when a camera is pointed at a sign.

Honest limits of the English CRNN model: its alphabet is **36 characters, 0-9 and a-z**. It has
no capitals and no punctuation, so "Gate 4B" reads back as "gate 4b". It wants reasonably large,
roughly horizontal text; words smaller than about 12 px tall come back as noise. For capitals,
punctuation or other scripts, drop in a different recognition model and charset - both are
constructor arguments.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from cctv_ai.config import MODEL_DIR

from .base import BaseDetector, Detection

# The CRNN_EN model's alphabet, in the order the network emits it. It is not downloaded with
# the model, and it is only ever these 36 symbols, so it lives here.
CHARSET_36_EN = "0123456789abcdefghijklmnopqrstuvwxyz"

DETECT_CANDIDATES = [
    MODEL_DIR / "text_detection_en_ppocrv3_2023may.onnx",
    MODEL_DIR / "text_detection_DB_IN50_2021sep.onnx",
    MODEL_DIR / "text_detection.onnx",
]
RECOGNISE_CANDIDATES = [
    MODEL_DIR / "text_recognition_CRNN_EN_2021sep.onnx",
    MODEL_DIR / "text_recognition.onnx",
]

# the recogniser was trained on 100x32 crops, normalised to roughly -1..1
RECOGNISER_SIZE = (100, 32)
RECOGNISER_SCALE = 1 / 127.5
RECOGNISER_MEAN = (127.5, 127.5, 127.5)
# the detector is a DB model trained on ImageNet-normalised input; its side must be a multiple of 32
DETECTOR_MEAN = (122.67891434, 116.66876762, 104.00698793)


def find_model(candidates: Sequence[Path], explicit: Optional[str | Path] = None) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    return next((p for p in candidates if p.exists()), None)


def models_available() -> bool:
    return find_model(DETECT_CANDIDATES) is not None and find_model(RECOGNISE_CANDIDATES) is not None


def order_quad(quad: np.ndarray) -> np.ndarray:
    """Put a detected quadrilateral's four corners in a fixed order: top-left, top-right,
    bottom-right, bottom-left. Without this the warp below can come out mirrored or upside
    down, and the reader returns gibberish for text that is not perfectly level."""
    points = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    by_sum = points.sum(axis=1)
    by_diff = np.diff(points, axis=1).reshape(-1)
    return np.array([
        points[np.argmin(by_sum)],    # top-left has the smallest x+y
        points[np.argmin(by_diff)],   # top-right has the smallest y-x
        points[np.argmax(by_sum)],    # bottom-right has the largest x+y
        points[np.argmax(by_diff)],   # bottom-left has the largest y-x
    ], dtype=np.float32)


def straighten(frame: np.ndarray, quad: np.ndarray, size: Tuple[int, int] = RECOGNISER_SIZE) -> np.ndarray:
    """Warp one detected quadrilateral into a flat `size` crop for the reader."""
    source = order_quad(quad)
    width, height = size
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(source, target), (width, height))


def quad_bbox(quad: np.ndarray, width: int, height: int) -> List[int]:
    points = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    x1 = int(max(0, math.floor(points[:, 0].min())))
    y1 = int(max(0, math.floor(points[:, 1].min())))
    x2 = int(min(width, math.ceil(points[:, 0].max())))
    y2 = int(min(height, math.ceil(points[:, 1].max())))
    return [x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)]


class TextOcrDetector(BaseDetector):
    """Finds every word in a frame and reads it.

    `max_words` is a guard rail, not a tuning knob: a noisy frame can produce hundreds of
    candidate boxes and the reader costs a network pass each, so the biggest ones win and the
    rest are dropped. Text is sorted by area first, so the signage you care about survives.
    """

    category = "text"

    def __init__(
        self,
        detect_model: Optional[str | Path] = None,
        recognise_model: Optional[str | Path] = None,
        charset: str = CHARSET_36_EN,
        input_size: int = 736,        # must be a multiple of 32
        binary_threshold: float = 0.3,
        polygon_threshold: float = 0.5,
        unclip_ratio: float = 2.0,
        max_candidates: int = 200,
        min_height: int = 10,         # a word shorter than this reads back as noise
        min_confidence: float = 0.0,
        max_words: int = 60,
    ):
        super().__init__("text")
        detect_path = find_model(DETECT_CANDIDATES, detect_model)
        recognise_path = find_model(RECOGNISE_CANDIDATES, recognise_model)
        if detect_path is None or recognise_path is None:
            missing = "text detection" if detect_path is None else "text recognition"
            raise FileNotFoundError(
                f"the {missing} model is not in models/. Run 'py download_ocr_models.py' "
                "to fetch both (about 36 MB, once)."
            )
        self.detect_path = detect_path
        self.recognise_path = recognise_path
        self.charset = charset
        self.input_size = int(input_size) // 32 * 32 or 32
        self.min_height = int(min_height)
        self.min_confidence = float(min_confidence)
        self.max_words = int(max_words)

        self.detector = cv2.dnn.TextDetectionModel_DB(str(detect_path))
        self.detector.setBinaryThreshold(float(binary_threshold))
        self.detector.setPolygonThreshold(float(polygon_threshold))
        self.detector.setUnclipRatio(float(unclip_ratio))
        self.detector.setMaxCandidates(int(max_candidates))
        self.detector.setInputParams(1 / 255.0, (self.input_size, self.input_size), DETECTOR_MEAN, True)

        self.reader = cv2.dnn.TextRecognitionModel(str(recognise_path))
        self.reader.setDecodeType("CTC-greedy")
        self.reader.setVocabulary(list(charset))
        self.reader.setInputParams(RECOGNISER_SCALE, RECOGNISER_SIZE, RECOGNISER_MEAN)

    @staticmethod
    def available(detect_model=None, recognise_model=None) -> bool:
        return (find_model(DETECT_CANDIDATES, detect_model) is not None
                and find_model(RECOGNISE_CANDIDATES, recognise_model) is not None)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []
        height, width = frame.shape[:2]
        try:
            quads, scores = self.detector.detect(frame)
        except cv2.error:
            return []
        if quads is None or len(quads) == 0:
            return []
        if scores is None or len(scores) != len(quads):
            scores = [1.0] * len(quads)

        # biggest words first, so the guard rail keeps the signage and drops the specks
        ranked = sorted(
            zip(quads, scores),
            key=lambda pair: cv2.contourArea(np.asarray(pair[0], dtype=np.float32).reshape(-1, 1, 2)),
            reverse=True,
        )[:self.max_words]

        found: List[Detection] = []
        for quad, score in ranked:
            quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
            box = quad_bbox(quad, width, height)
            if box[3] - box[1] < self.min_height:
                continue
            crop = straighten(frame, quad)
            if crop.size == 0:
                continue
            try:
                word = self.reader.recognize(crop).strip()
            except cv2.error:
                continue
            if not word:
                continue
            confidence = float(score)
            if confidence < self.min_confidence:
                continue
            found.append(Detection(
                category="text",
                class_name=word,
                confidence=confidence,
                bbox=box,
                metadata={"source": "ocr", "text": word,
                          "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in quad]},
            ))
        return found

    # -- turning words back into readable lines -----------------------------

    @staticmethod
    def to_lines(detections: Sequence[Detection], line_tolerance: float = 0.6) -> List[Dict]:
        """Group word boxes into lines and sort them into reading order.

        The detector returns words in no particular order. Two words belong to the same line
        when their vertical centres are within `line_tolerance` of a word's height - a ratio,
        not a pixel count, so it works the same on a 480 px frame and a 4K one.
        """
        words = [d for d in detections if d.category == "text" and d.class_name]
        if not words:
            return []
        boxed = sorted(words, key=lambda d: (d.bbox[1] + d.bbox[3]) / 2)

        lines: List[List[Detection]] = []
        for word in boxed:
            centre = (word.bbox[1] + word.bbox[3]) / 2
            height = max(1, word.bbox[3] - word.bbox[1])
            for line in lines:
                last = line[-1]
                last_centre = (last.bbox[1] + last.bbox[3]) / 2
                if abs(centre - last_centre) <= line_tolerance * max(height, last.bbox[3] - last.bbox[1]):
                    line.append(word)
                    break
            else:
                lines.append([word])

        result = []
        for line in lines:
            line.sort(key=lambda d: d.bbox[0])                      # left to right
            result.append({
                "text": " ".join(d.class_name for d in line),
                "confidence": round(float(np.mean([d.confidence for d in line])), 3),
                "bbox": [min(d.bbox[0] for d in line), min(d.bbox[1] for d in line),
                         max(d.bbox[2] for d in line), max(d.bbox[3] for d in line)],
                "words": len(line),
            })
        result.sort(key=lambda line: line["bbox"][1])               # top to bottom
        return result

    def read_text(self, frame: np.ndarray) -> Dict:
        """Everything in one call: the words, the lines, and the whole thing as one string."""
        detections = self.detect(frame)
        lines = self.to_lines(detections)
        return {
            "text": "\n".join(line["text"] for line in lines),
            "lines": lines,
            "words": [d.as_dict() for d in detections],
            "word_count": len(detections),
        }
