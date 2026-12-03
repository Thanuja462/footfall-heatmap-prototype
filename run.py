"""Command-line entry point.

Example:
    python run.py --video samples/lowq_cse_dept.mp4 --out outputs/demo
    python run.py --video cam3.mp4 --out outputs/cam3 --homography calib/cam3.json
"""
import argparse
import json
from footfall.pipeline import run

_last = [-1]


def _progress(p, m):
    step = int(p * 20)
    if step != _last[0]:
        _last[0] = step
        print(f"[{p*100:5.1f}%] {m}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Footfall density & congestion heatmapping from CCTV")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--weights", default="weights/yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--homography", default=None, help="optional manual calibration JSON")
    ap.add_argument("--hfov", type=float, default=60.0, help="camera horizontal field of view (deg)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-enhance", action="store_true", help="skip low-quality frame enhancement (ablation)")
    a = ap.parse_args()
    s = run(a.video, a.out, weights=a.weights, conf=a.conf, max_frames=a.max_frames,
            homography_json=a.homography, hfov_deg=a.hfov, write_video=not a.no_video, enhance=not a.no_enhance,
            progress=_progress)
    print()
    print(json.dumps({k: v for k, v in s.items() if k != "top_hotspots"}, indent=2, default=float))
