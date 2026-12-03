"""Stage 3 - Scene structure & depth estimation (self-calibration).

No manual calibration is needed. We use the people themselves as a ruler.
On a flat ground plane seen by a pinhole camera, a person's pixel height h
grows linearly with how far below the horizon their feet are:

        h = (H_person / H_cam) * (y_foot - y_horizon)

Fitting this line over many detections (median height per image band, so
near and far people get equal weight) gives:
  * y_horizon  - the horizon row (where depth -> infinity)
  * H_cam      - camera height above ground (metres), using H_person = 1.7 m

From these, every ground pixel (x, y) maps to metric ground coordinates:
        Z (depth)   = f * H_cam / (y - y_horizon)
        X (lateral) = (x - cx) * H_cam / (y - y_horizon)

This gives a per-pixel depth map of the ground and the bird's-eye (top)
view used for the density heatmap. If the site is surveyed, a manual
4-point homography can be supplied instead (see ManualHomography).
"""
import json
import numpy as np
import cv2


class GroundModel:
    def __init__(self, y_horizon, cam_height, focal, cx, img_w, img_h):
        self.y_h = float(y_horizon)
        self.Hc = float(cam_height)
        self.f = float(focal)
        self.cx = float(cx)
        self.W, self.H = int(img_w), int(img_h)
        self.min_dy = 4.0  # ignore pixels too close to the horizon

    # ---------- self-calibration ----------
    @classmethod
    def calibrate(cls, samples, img_w, img_h, person_h=1.7, hfov_deg=60.0, n_bands=12, min_per_band=15):
        """samples: list of (y_foot, pixel_height) from fully visible people.

        Band-balanced robust fit: the image is cut into horizontal bands and the
        median person height of each band is used, so every distance range gets
        equal say. (Blurry footage detects many more near people than far ones;
        an ordinary fit would be dominated by them.) A line h = a*y + b is then
        fitted through the band medians.
        """
        s = np.asarray(samples, float)
        if len(s) < 10:
            raise ValueError("Need at least 10 person detections to self-calibrate")
        y, h = s[:, 0], s[:, 1]
        edges = np.linspace(0, img_h, n_bands + 1)
        by, bh, bn = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (y >= lo) & (y < hi)
            if k.sum() >= min_per_band:
                by.append(np.median(y[k])); bh.append(np.median(h[k])); bn.append(int(k.sum()))
        if len(by) < 3:  # too few bands: fall back to a plain robust fit on all samples
            by, bh = y, h
        a, b = np.polyfit(by, bh, 1)
        if a <= 0:
            raise ValueError("Calibration failed - not enough perspective variation")
        y_h = -b / a
        Hc = person_h / a
        f = (img_w / 2) / np.tan(np.radians(hfov_deg / 2))
        m = cls(y_h, Hc, f, img_w / 2, img_w, img_h)
        m.fit_info = dict(slope=float(a), intercept=float(b), bands=len(bn), samples=int(len(s)),
                          band_y=[float(v) for v in by][:n_bands], band_h=[float(v) for v in bh][:n_bands],
                          person_height_m=person_h, hfov_deg=hfov_deg)
        return m

    # ---------- projections ----------
    def to_ground(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        dy = np.maximum(y - self.y_h, self.min_dy)
        return (x - self.cx) * self.Hc / dy, self.f * self.Hc / dy

    def to_image(self, X, Z):
        X, Z = np.asarray(X, float), np.asarray(Z, float)
        dy = self.f * self.Hc / np.maximum(Z, 1e-6)
        return self.cx + X * dy / self.Hc, self.y_h + dy

    def depth_map(self):
        """Metric depth (m) for every ground pixel; NaN above the horizon."""
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        X, Z = self.to_ground(xx, yy)
        Z = Z.astype(np.float32)
        Z[yy <= self.y_h + self.min_dy] = np.nan
        return Z

    def to_dict(self):
        d = dict(y_horizon=self.y_h, cam_height_m=self.Hc, focal_px=self.f, cx=self.cx,
                 img_w=self.W, img_h=self.H)
        d.update(getattr(self, "fit_info", {}))
        return d


class ManualHomography:
    """Optional: 4 image points -> 4 known ground points (metres)."""

    def __init__(self, img_pts, ground_pts):
        self.Hm = cv2.getPerspectiveTransform(np.float32(img_pts), np.float32(ground_pts))
        self.Hinv = np.linalg.inv(self.Hm)

    def to_ground(self, x, y):
        p = np.stack([np.ravel(x), np.ravel(y), np.ones(np.size(x))]).astype(float)
        q = self.Hm @ p
        return (q[0] / q[2]).reshape(np.shape(x)), (q[1] / q[2]).reshape(np.shape(x))

    def to_image(self, X, Z):
        p = np.stack([np.ravel(X), np.ravel(Z), np.ones(np.size(X))]).astype(float)
        q = self.Hinv @ p
        return (q[0] / q[2]).reshape(np.shape(X)), (q[1] / q[2]).reshape(np.shape(X))

    @classmethod
    def from_json(cls, path):
        d = json.load(open(path))
        return cls(d["image_points"], d["ground_points_m"])
