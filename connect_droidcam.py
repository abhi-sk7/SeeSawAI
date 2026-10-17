"""Find the phone and start a camera on it, without you typing an IP address.

  py connect_droidcam.py                 # look once, start a camera on whatever is found
  py connect_droidcam.py --watch         # keep looking; open the app and it connects itself
  py connect_droidcam.py --list          # just show what is there, start nothing

It looks in both places a phone can appear, because DroidCam has two completely different modes
and people mix them up:

  1. **The Windows client.** You connect the phone in the DroidCam desktop app and it creates a
     *virtual webcam*. The source is then a plain index - 0, 1, 2 - not a URL. This is the
     better quality route and the one to prefer.
  2. **The phone's own server.** The app on the phone serves video straight onto the network,
     and the source is a URL like http://192.168.1.42:4747/video. No desktop client needed.
     IP Webcam does the same thing on port 8080.

Both are checked by actually opening them and reading a frame, because a port that accepts a
connection is not the same as a port that gives you video.

The scan only covers the subnet this PC is on. If the phone is on mobile data, or on a guest
network, or on 5 GHz while the PC is on a different VLAN, nothing will be found - and that is
the usual reason this fails, not the app.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import cv2

# port -> the paths that app serves video on, best first
CAMERA_PORTS = {
    4747: ["/video", "/mjpegfeed?640x480"],   # DroidCam
    4343: ["/video"],                          # DroidCam over HTTPS-ish
    8080: ["/video", "/videofeed"],            # IP Webcam
    8081: ["/video"],
}
PROBE_TIMEOUT = 0.4
MAX_INDEX = 6


def local_ipv4() -> Optional[str]:
    """This PC's address on the network it would use to reach the phone."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))     # no packet is sent; this just picks the route
        return sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()


def webcam_indices(max_index: int = MAX_INDEX) -> List[int]:
    """Virtual webcams that actually hand over a frame - the DroidCam client route.

    Both Windows capture backends are tried, and that is not belt and braces: the DroidCam
    virtual camera shows up under MSMF but **not** under DirectShow on this machine. Checking
    only DSHOW reports "no camera found" while the client is sitting there connected, which
    sends you looking for a network fault that does not exist.
    """
    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY] if hasattr(cv2, "CAP_MSMF") else [cv2.CAP_ANY]
    found = []
    for index in range(max_index):
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            try:
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        found.append(index)
                        break
            except cv2.error:
                pass
            finally:
                cap.release()
    return found


def port_open(address: Tuple[str, int]) -> Optional[Tuple[str, int]]:
    host, port = address
    sock = socket.socket()
    sock.settimeout(PROBE_TIMEOUT)
    try:
        return address if sock.connect_ex((host, port)) == 0 else None
    finally:
        sock.close()


def scan_subnet(my_ip: str, workers: int = 400) -> List[Tuple[str, int]]:
    network = ipaddress.ip_network(f"{my_ip}/24", strict=False)
    targets = [(str(host), port) for host in network.hosts() for port in CAMERA_PORTS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [hit for hit in pool.map(port_open, targets) if hit]


def gives_video(url: str, timeout: float = 4.0) -> bool:
    """Open it and read one frame. A web page on port 8080 is not a camera."""
    cap = cv2.VideoCapture(url)
    try:
        if not cap.isOpened():
            return False
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                return True
        return False
    finally:
        cap.release()


def find_sources(quiet: bool = False) -> List[dict]:
    """Everything that will actually produce video, best first."""
    found: List[dict] = []

    for index in webcam_indices():
        found.append({"source": str(index), "kind": "DroidCam client (virtual webcam)",
                      "detail": f"webcam index {index}"})
    if found and not quiet:
        print(f"found {len(found)} virtual webcam(s) - the DroidCam client is connected")

    my_ip = local_ipv4()
    if my_ip is None:
        if not quiet:
            print("this PC has no network address; only the webcam route is possible")
        return found
    if not quiet:
        print(f"scanning {my_ip.rsplit('.', 1)[0]}.0/24 for a phone serving video...")

    for host, port in scan_subnet(my_ip):
        for path in CAMERA_PORTS[port]:
            url = f"http://{host}:{port}{path}"
            if gives_video(url):
                app = "DroidCam" if port in (4747, 4343) else "IP Webcam"
                found.append({"source": url, "kind": f"{app} on the phone", "detail": f"{host}:{port}"})
                break
    return found


def start_camera(api: str, camera_id: str, source: str, features: List[str]) -> dict:
    body = json.dumps({"camera_id": camera_id, "source": source, "every_n": 2,
                       "width": 640, "features": features}).encode()
    request = urllib.request.Request(api.rstrip("/") + "/cameras", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="the running server (default: %(default)s)")
    parser.add_argument("--camera", default="phone", help="camera id to create (default: %(default)s)")
    parser.add_argument("--features", default="person,face_access",
                        help="comma separated feature keys (default: %(default)s)")
    parser.add_argument("--list", action="store_true", help="show what is there and stop")
    parser.add_argument("--watch", action="store_true",
                        help="keep looking until a phone appears, then start the camera")
    parser.add_argument("--every", type=float, default=6.0, help="seconds between attempts with --watch")
    args = parser.parse_args(argv)

    while True:
        sources = find_sources()
        if sources:
            break
        print("\nNothing found. The usual reasons, in order:")
        print("  1. the DroidCam app is not open on the phone, or its stream is not started")
        print("  2. the phone is on mobile data, or on a different WiFi from this PC")
        print(f"     (this PC is on {local_ipv4()}; the phone must be on the same 192.168.x.x)")
        print("  3. the DroidCam Windows client is open but not connected to the phone")
        if not args.watch:
            print("\nRun again with --watch and it will connect by itself once you open the app.")
            return 1
        print(f"\nwatching... open the app on the phone (checking again in {args.every:.0f}s, Ctrl+C to stop)\n")
        try:
            time.sleep(args.every)
        except KeyboardInterrupt:
            return 1

    print("\nUsable video sources:")
    for i, item in enumerate(sources, 1):
        print(f"  {i}. {item['source']}   <- {item['kind']} ({item['detail']})")

    if args.list:
        print("\nPaste one of those into the Live cameras tab, or drop the --list flag to start it here.")
        return 0

    best = sources[0]
    features = [f.strip() for f in args.features.split(",") if f.strip()]
    print(f"\nstarting camera '{args.camera}' on {best['source']} with: {', '.join(features)}")
    try:
        status = start_camera(args.api, args.camera, best["source"], features)
    except urllib.error.HTTPError as exc:
        print(f"the server refused it: HTTP {exc.code} {exc.read().decode(errors='replace')[:200]}")
        return 1
    except OSError as exc:
        print(f"cannot reach the server at {args.api} ({exc}). Start it with 'py run_api.py'.")
        return 1

    print(f"started: {status.get('camera_id')} ({status.get('state')})")
    print(f"watch it at {args.api.rstrip('/')}/  ->  Live cameras tab")
    return 0


if __name__ == "__main__":
    sys.exit(main())
