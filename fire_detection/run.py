"""Run fire detection on a camera, a phone, an RTSP stream or a video file.

  py run.py 0                                  # webcam / DroidCam virtual camera
  py run.py clips/fire_test.mp4                # a recorded clip
  py run.py http://192.168.1.15:4747/video     # phone over Wi-Fi
  py run.py rtsp://user:pass@192.168.1.10:554/Streaming/Channels/102

Useful flags:
  --detector cv       force the colour detector even if a model is installed
  --detector onnx     force the trained model
  --every 2           run detection on every 2nd frame (faster on a weak CPU)
  --record out.avi    save the annotated video
  --headless          no window, console only (for a server or a quick test)
  --strict            needs more frames of agreement before it alerts (fewer false alarms)

Press q to quit. Alerts print to the console and append to alerts.log.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from fire import config
from fire.confirm import Confirmer
from fire.onnx_detector import build_detector
from fire.pipeline import FirePipeline, mask_credentials


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="camera index, video file, http:// or rtsp:// URL")
    parser.add_argument("--detector", default="auto", choices=["auto", "cv", "onnx"],
                        help="auto = the trained model if models/fire.onnx exists (default)")
    parser.add_argument("--model", default=None, help="path to a different .onnx file")
    parser.add_argument("--every", type=int, default=1, help="detect on every Nth frame")
    parser.add_argument("--conf", type=float, default=None, help="override the detector's threshold")
    parser.add_argument("--smoke", action="store_true", help="also look for smoke (colour detector only)")
    parser.add_argument("--strict", action="store_true",
                        help="6 of 10 frames must agree instead of 4 of 8: fewer false alarms, slower to fire")
    parser.add_argument("--record", default=None, help="save the annotated video here")
    parser.add_argument("--log", default="alerts.log", help="append alerts as JSON lines here")
    parser.add_argument("--headless", action="store_true", help="no window")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    try:
        detector = build_detector(args.detector, args.model, detect_smoke=args.smoke or None)
    except FileNotFoundError as exc:
        print(f"\n{exc}\n")
        return 2
    if args.conf is not None:
        detector.conf = float(args.conf)

    confirmer = Confirmer(confirm_hits=6, window=10) if args.strict else Confirmer()
    log_path = Path(args.log) if args.log else None

    def on_alert(alert):
        print(f"\n  *** {alert.message}  (frame {alert.frame_no})", flush=True)
        if log_path:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(alert.as_dict()) + "\n")

    window = "Fire detection - press q to quit"

    def on_frame(frame, pipe):
        if args.headless:
            if pipe.frame_no % 30 == 0:
                print(f"  frame {pipe.frame_no}  {pipe.fps:.1f} fps  "
                      f"detect {pipe.detect_ms:.0f} ms  alerts {len(pipe.alerts)}", flush=True)
            return
        cv2.imshow(window, frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            pipe.stop()

    pipeline = FirePipeline(
        args.source, detector, confirmer,
        every_n=args.every, on_frame=on_frame, on_alert=on_alert,
        max_frames=args.max_frames or None, record=args.record,
    )

    print(f"source   : {mask_credentials(args.source)}")
    print(f"detector : {getattr(detector, 'name', type(detector).__name__)}")
    print(f"confirm  : {confirmer.confirm_hits} of the last {confirmer.window} frames, "
          f"then one alert every {confirmer.cooldown:.0f}s")
    print("running. Press q in the window to stop.\n", flush=True)

    started = time.perf_counter()
    try:
        pipeline.run()
    except KeyboardInterrupt:
        pipeline.stop()
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    summary = pipeline.summary()
    print("\n--- done ---")
    print(f"  {summary['frames']} frames in {time.perf_counter() - started:.1f}s "
          f"({summary['fps']} fps, detection {summary['detect_ms']} ms)")
    print(f"  alerts: {summary['alerts']}  {summary['alerts_by_label'] or ''}")
    if summary["first_alert_frame"]:
        print(f"  first alert at frame {summary['first_alert_frame']}")
    if summary["last_error"]:
        print(f"  error: {summary['last_error']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
