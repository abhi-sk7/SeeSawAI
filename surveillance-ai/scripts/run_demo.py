"""Run the platform on a camera or a clip, end to end.

  py scripts/run_demo.py samples/videos/vtest_pedestrians.avi
  py scripts/run_demo.py 0 --client buildco_site
  py scripts/run_demo.py http://192.168.1.15:4747/video --track person
  py scripts/run_demo.py clip.mp4 --ask "how many people right now"

It loads whichever modules the client bought, runs them at their own frequencies, tracks
everything, and prints what it found. `--ask` runs a search against the live tracks at the end,
which is the quickest way to see that the count in the answer and the count on the screen are
the same number.

Modules whose weights are not installed are skipped with a note rather than stopping the run.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai.common.registry import Registry, load_client_registry     # noqa: E402
from ai.common.search import QueryError, ask                      # noqa: E402
from ai.orchestrator import Orchestrator                          # noqa: E402

COLOURS = {"person": (80, 220, 80), "car": (255, 160, 60), "truck": (255, 160, 60),
           "bus": (255, 160, 60), "motorcycle": (255, 160, 60), "bicycle": (255, 160, 60),
           "fire": (0, 0, 255), "smoke": (160, 160, 160), "face": (200, 120, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, origin, colour, scale=0.45):
    cv2.putText(img, text, origin, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, origin, FONT, scale, colour, 1, cv2.LINE_AA)


def draw(frame, result, orchestrator):
    out = frame.copy()
    height, width = out.shape[:2]
    for track in result.tracks:
        x1, y1, x2, y2 = track.bbox
        colour = COLOURS.get(track.label, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        text = f"{track.label} #{track.track_id}"
        if track.attrs.get("activity"):
            text += f" [{track.attrs['activity']}]"
        if track.attrs.get("ppe_missing"):
            text += " NO-" + track.attrs["ppe_missing"][0].upper()
        label(out, text, (x1, max(12, y1 - 6)), colour)

    counts = result.counts()
    summary = "  ".join(f"{k.upper()} {v}" for k, v in sorted(counts.items())) or "nothing in view"
    label(out, summary, (10, 26), (255, 255, 255), 0.7)
    totals = "  ".join(f"{k} {v}" for k, v in sorted(orchestrator.tracker.totals.items()))
    label(out, f"seen in total: {totals or '-'}", (10, 48), (200, 200, 200))
    timings = "  ".join(f"{k} {v:.0f}ms" for k, v in result.timings_ms.items())
    label(out, f"frame {result.frame_no}   {timings}", (10, height - 12), (180, 180, 180))

    crowd = result.readings.get("crowd")
    if crowd:
        label(out, f"crowd: {crowd['count']} ({crowd['level']}, by {crowd['method']})",
              (width - 300, 26), (255, 200, 0), 0.6)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="camera index, video file, http:// or rtsp:// URL")
    parser.add_argument("--client", default=None, help="client name from configs/features.yaml")
    parser.add_argument("--modules", nargs="*", default=None, help="override the module list")
    parser.add_argument("--track", nargs="*", default=None,
                        help="track only these labels, e.g. --track person bag")
    parser.add_argument("--ask", default=None, help="run a search over the final tracks")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--record", default=None)
    args = parser.parse_args(argv)

    features = ROOT / "configs" / "features.yaml"
    if args.modules is not None:
        registry = Registry(enabled=args.modules, root=ROOT)
    elif args.client and features.exists():
        registry = load_client_registry(features, args.client, root=ROOT)
    else:
        registry = Registry(root=ROOT)

    orchestrator = Orchestrator(registry, camera_id="DEMO-CAM", track_labels=args.track)
    ready = orchestrator.module_keys()
    missing = [k for k in registry.order() if k not in ready]

    print(f"client   : {args.client or 'all modules'}")
    print(f"running  : {', '.join(ready) or 'none'}")
    if missing:
        print(f"skipped  : {', '.join(missing)}  (no weights - py scripts/train.py <module>)")
    print(f"tracking : {', '.join(args.track) if args.track else 'everything'}")
    print(f"source   : {args.source}\n")
    if not ready:
        print("No module can run. Train one first, or check scripts/status.py.")
        return 2

    text = str(args.source)
    capture = cv2.VideoCapture(int(text) if text.isdigit() else text)
    if not capture.isOpened():
        print(f"cannot open {args.source}")
        return 2

    writer = None
    window = "surveillance-ai  -  press q to quit"
    started = time.perf_counter()
    result = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = orchestrator.process(frame)
            painted = draw(frame, result, orchestrator)

            if args.record:
                if writer is None:
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"MJPG"), 10,
                                             (painted.shape[1], painted.shape[0]))
                writer.write(painted)
            for alert in result.alerts:
                print(f"  *** ALERT {alert.get('severity','').upper()}: {alert.get('message')}")
            for key, error in result.errors.items():
                print(f"  !!! {key} failed: {error}")

            if args.headless:
                if result.frame_no % 25 == 0:
                    print(f"  frame {result.frame_no}  {result.counts()}")
            else:
                cv2.imshow(window, painted)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            if args.max_frames and result.frame_no >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    elapsed = time.perf_counter() - started
    frames = result.frame_no if result else 0
    print(f"\n--- done ---")
    print(f"  {frames} frames in {elapsed:.1f}s ({frames / max(elapsed, 1e-6):.1f} fps)")
    print(f"  in view at the end : {result.counts() if result else {}}")
    print(f"  seen in total      : {dict(orchestrator.tracker.totals)}")
    print(f"  ids handed back    : {orchestrator.tracker.revived} "
          f"(people who stepped out of view and came back)")
    if result and result.timings_ms:
        print(f"  per module (last)  : " +
              ", ".join(f"{k} {v:.0f}ms" for k, v in result.timings_ms.items()))

    if args.ask and result:
        print(f"\n--- search ---")
        try:
            answer = ask(args.ask, result.searchable())
            print(f"  Q: {answer.question}")
            print(f"  A: {answer.answer}")
            print(f"     parsed as : {answer.query.describe()}")
            print(f"     by camera : {answer.by_camera}")
            print(f"     evidence  : {len(answer.items)} tracked objects")
        except QueryError as exc:
            print(f"  cannot answer that one: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
