"""End-to-end pipeline: video in -> heatmaps, congestion metrics, reports out.

Pass 1: enhance every frame, detect + track people, store detections.
        Self-calibrate scene structure/depth from the detections.
Pass 2: project people to the ground plane, compute density, render.
For a live stream the same code runs with a warm-up window for calibration.
"""
import csv
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np

from .enhance import FrameEnhancer
from .detect import PersonTracker
from .geometry import GroundModel, ManualHomography
from .density import GroundGrid, level_of_service, FRUIN_LOS
from .render import Renderer, stack_h, LOS_COLORS, colorize, blend


def run(video, out_dir, weights="weights/yolov8n.pt", conf=0.25, max_frames=None,
        homography_json=None, px_per_m=20, sigma_m=0.6, min_track_frames=10, min_track_conf=0.4,
        hfov_deg=60.0, progress=None, write_video=True, enhance=True):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    src_w, src_h = int(cap.get(3)), int(cap.get(4))

    enh = FrameEnhancer() if enhance else (lambda f: f)
    trk = PersonTracker(weights, conf=conf)

    # ---------------- Pass 1: detect & track ----------------
    dets, samples, bg_frames, cache = [], [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        f = enh(frame)
        people = trk(f)
        dets.append(people)
        cache.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])  # reuse in pass 2
        H, W = f.shape[:2]
        for p in people:
            x1, y1, x2, y2 = p.box
            if y2 < 0.92 * H and y1 > 2 and p.conf > 0.4:  # fully visible people only (not cut by frame edge)
                samples.append((y2, y2 - y1))
        if i % max(1, total // 40 if total else 10) == 0:
            bg_frames.append(f)
        i += 1
        if progress:
            progress(0.6 * i / max(total, 1), f"Detecting people: frame {i}/{total}")
    cap.release()
    n = len(dets)
    background = np.median(np.stack(bg_frames), axis=0).astype(np.uint8)

    # ---------------- Structure & depth ----------------
    if homography_json:
        ground = ManualHomography.from_json(homography_json)
        calib = {"mode": "manual_homography"}
    else:
        ground = GroundModel.calibrate(samples, W, H, hfov_deg=hfov_deg)
        calib = {"mode": "self_calibrated", **ground.to_dict()}

    # ground extent from where people actually walk (robust percentiles)
    allX, allZ = [], []
    for people in dets:
        for p in people:
            X, Z = ground.to_ground(*p.foot)
            allX.append(float(X)); allZ.append(float(Z))
    allX, allZ = np.array(allX), np.array(allZ)
    xr = (np.percentile(allX, 1) - 3, np.percentile(allX, 99) + 3)
    _, zmin_img = ground.to_ground(W / 2, H - 1)
    zr = (max(float(zmin_img) - 1, 0.5), np.percentile(allZ, 99) + 4)
    grid = GroundGrid(xr, zr, px_per_m=px_per_m, sigma_m=sigma_m)
    rend = Renderer(ground, grid, background)

    # ---------------- Pass 2: density & rendering ----------------
    # keep only real tracks: long enough and confidently detected on average
    track_len, track_conf = defaultdict(int), defaultdict(float)
    for people in dets:
        for p in people:
            track_len[p.track_id] += 1
            track_conf[p.track_id] += p.conf
    valid_ids = {k for k, v in track_len.items()
                 if k >= 0 and v >= min_track_frames and track_conf[k] / v >= min_track_conf}

    writer = None
    rows, peak = [], {"density": 0, "frame": 0}
    seen = set()
    vmax_live = 1.0  # p/m^2 at full colour (live)
    zone_peak = None
    snap_idx = None
    for k in range(n):
        f = cv2.imdecode(cache[k], cv2.IMREAD_COLOR)
        people = [p for p in dets[k] if p.track_id in valid_ids]
        feet = np.array([p.foot for p in people]) if people else np.zeros((0, 2))
        X, Z = ground.to_ground(feet[:, 0], feet[:, 1]) if len(feet) else (np.array([]), np.array([]))
        dens = grid.density(X, Z)
        grid.accumulate(dens, 1.0 / fps)
        zones = grid.zone_counts(X, Z)
        zone_peak = zones if zone_peak is None else np.maximum(zone_peak, zones)
        pk = float(dens.max())
        los, label = level_of_service(float(zones.max()) if zones.size else 0)
        seen.update(p.track_id for p in people if p.track_id in valid_ids)
        if pk > peak["density"]:
            peak = {"density": pk, "frame": k, "count": len(people)}
        rows.append(dict(frame=k, time_s=round(k / fps, 2), people_in_view=len(people),
                         unique_footfall_so_far=len(seen), peak_kernel_density_p_m2=round(pk, 3),
                         peak_zone_density_p_m2=round(float(zones.max()), 3), los=los))
        if write_video or k == n // 2:
            cam = rend.camera_panel(f, people, dens, vmax_live)
            bev = rend.bev_panel(dens, (X, Z), [p.track_id for p in people], vmax_live)
            Renderer.hud(cam, [(f"t={k/fps:5.1f}s  in view: {len(people)}  footfall: {len(seen)}", None),
                               (f"Congestion LOS {los} - {label}", LOS_COLORS[los])])
            Renderer.hud(bev, [("TOP VIEW (metres)", None)])
            panel = stack_h(cam, bev, 480)
            if writer is None and write_video:
                writer = cv2.VideoWriter(os.path.join(out_dir, "output_dashboard.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (panel.shape[1], panel.shape[0]))
            if write_video:
                writer.write(panel)
            if k == peak["frame"] or snap_idx is None:
                cv2.imwrite(os.path.join(out_dir, "snapshot_peak.jpg"), panel); snap_idx = k
        if progress:
            progress(0.6 + 0.35 * (k + 1) / n, f"Mapping density: frame {k+1}/{n}")
    if writer:
        writer.release()

    # ---------------- Reports ----------------
    with open(os.path.join(out_dir, "per_frame_metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    cum = grid.cum  # person-seconds per m^2
    np.save(os.path.join(out_dir, "footfall_heat_grid.npy"), cum)
    vmax_cum = float(np.percentile(cum[cum > 0], 99.5)) if (cum > 0).any() else 1
    heat, a = colorize(cum, vmax_cum)
    bev_cum = rend.draw_grid(blend(rend.bev_bg, heat, a))
    cv2.imwrite(os.path.join(out_dir, "topview_footfall_heatmap.png"), bev_cum)
    cam_cum = blend(background, *colorize(rend.ground_overlay(cum), vmax_cum))
    cv2.imwrite(os.path.join(out_dir, "camera_footfall_heatmap.png"), cam_cum)
    cv2.imwrite(os.path.join(out_dir, "background_structure.png"), background)
    cv2.imwrite(os.path.join(out_dir, "topview_structure.png"), rend.draw_grid(rend.bev_bg.copy()))
    if isinstance(ground, GroundModel):
        dm = ground.depth_map()
        dmn = np.nan_to_num(np.clip(dm / np.nanpercentile(dm, 98), 0, 1), nan=1.0)
        cmap = cv2.applyColorMap((255 - dmn * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        dimg = cv2.addWeighted(background, 0.6, cmap, 0.4, 0)
        for zc in range(5, int(np.nanmax(np.where(np.isfinite(dm), dm, 0)) if np.isfinite(dm).any() else 0) , 5):
            if zc > zr[1] + 10:
                break
            ys = ground.to_image(0, zc)[1]
            if ys < 25 or (zc > 5 and ground.to_image(0, zc - 5)[1] - ys < 22):
                break
            if 0 <= ys < H:
                cv2.line(dimg, (0, int(ys)), (W, int(ys)), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(dimg, f"{zc} m", (6, int(ys) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out_dir, "depth_map.png"), dimg)
        np.save(os.path.join(out_dir, "calibration_samples.npy"), np.array(samples))

    # hotspots: top zones by cumulative heat
    zs = grid.zone_m
    nz, nx = zone_peak.shape
    zone_heat = []
    for i_ in range(nz):
        for j_ in range(nx):
            v0, v1 = int(i_ * zs * grid.ppm), int((i_ + 1) * zs * grid.ppm)
            u0, u1 = int(j_ * zs * grid.ppm), int((j_ + 1) * zs * grid.ppm)
            zone_heat.append(dict(zone=f"R{i_+1}C{j_+1}",
                                  x_m=f"{grid.x0 + j_*zs:.0f}..{grid.x0 + (j_+1)*zs:.0f}",
                                  depth_m=f"{grid.z1 - (i_+1)*zs:.0f}..{grid.z1 - i_*zs:.0f}",
                                  person_seconds=float(cum[v0:v1, u0:u1].sum() * grid.cell_area),
                                  peak_density_p_m2=float(zone_peak[i_, j_])))
    zone_heat.sort(key=lambda d: -d["person_seconds"])
    with open(os.path.join(out_dir, "zone_hotspots.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(zone_heat[0].keys())); w.writeheader(); w.writerows(zone_heat)

    counts = np.array([r["people_in_view"] for r in rows])
    los_counts = {c: sum(1 for r in rows if r["los"] == c) for c, _, _ in FRUIN_LOS}
    summary = dict(
        video=os.path.basename(video), source_resolution=f"{src_w}x{src_h}", fps=fps, frames=n,
        duration_s=round(n / fps, 1), processing_time_s=round(time.time() - t0, 1),
        unique_footfall=len(valid_ids), avg_people_in_view=round(float(counts.mean()), 2),
        max_people_in_view=int(counts.max()), peak_kernel_density_p_m2=round(peak["density"], 3),
        peak_time_s=round(peak["frame"] / fps, 1),
        mapped_area_m=f"{grid.x1-grid.x0:.0f} x {grid.z1-grid.z0:.0f}",
        los_frame_share={k: round(v / n, 3) for k, v in los_counts.items()},
        top_hotspots=zone_heat[:5], calibration=calib)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2, default=float)
    from .charts import make_charts
    make_charts(out_dir, summary, grid, cum, rend.bev_bg)
    if progress:
        progress(1.0, "Done")
    return summary
