"""Stage 4 - Footfall density & congestion on the top-view ground grid.

* Each person's foot point is projected to metric ground coordinates.
* A Gaussian kernel (integral = 1 person) is placed at each point, so the
  grid value is a true density in persons per square metre (p/m^2).
* Instantaneous density -> live congestion level.
* Accumulated density over time -> footfall heat (person-seconds per m^2),
  showing where people walk and linger most.
* Congestion levels follow Fruin's pedestrian Level of Service (LOS) for
  walkways (persons/m^2). Thresholds are configurable.
"""
import numpy as np
import cv2

# Fruin walkway LOS, upper bounds in persons / m^2
FRUIN_LOS = [("A", 0.31, "Free flow"), ("B", 0.43, "Minor conflicts"), ("C", 0.72, "Restricted"),
             ("D", 1.08, "Dense"), ("E", 2.17, "Congested"), ("F", np.inf, "Critical / jam")]


def level_of_service(density):
    for code, ub, label in FRUIN_LOS:
        if density < ub:
            return code, label
    return "F", "Critical / jam"


class GroundGrid:
    def __init__(self, x_range, z_range, px_per_m=20, sigma_m=0.6, zone_m=2.0):
        self.x0, self.x1 = x_range
        self.z0, self.z1 = z_range
        self.ppm = px_per_m
        self.W = int(np.ceil((self.x1 - self.x0) * px_per_m))
        self.H = int(np.ceil((self.z1 - self.z0) * px_per_m))
        self.sigma_px = sigma_m * px_per_m
        self.zone_m = zone_m
        self.cell_area = (1.0 / px_per_m) ** 2
        self.cum = np.zeros((self.H, self.W), np.float32)
        self.frames = 0

    # far side of the scene at the top of the map, camera at the bottom
    def to_px(self, X, Z):
        u = (np.asarray(X) - self.x0) * self.ppm
        v = (self.z1 - np.asarray(Z)) * self.ppm
        return u, v

    def to_ground(self, u, v):
        return self.x0 + np.asarray(u) / self.ppm, self.z1 - np.asarray(v) / self.ppm

    def density(self, X, Z):
        """Instantaneous density map (p/m^2) for the given ground points."""
        d = np.zeros((self.H, self.W), np.float32)
        u, v = self.to_px(X, Z)
        for ui, vi in zip(np.atleast_1d(u), np.atleast_1d(v)):
            iu, iv = int(round(ui)), int(round(vi))
            if 0 <= iu < self.W and 0 <= iv < self.H:
                d[iv, iu] += 1.0
        if d.any():
            d = cv2.GaussianBlur(d, (0, 0), self.sigma_px, borderType=cv2.BORDER_CONSTANT)
        return d / self.cell_area  # persons per m^2

    def accumulate(self, dens, dt):
        self.cum += dens * dt
        self.frames += 1

    def zone_counts(self, X, Z):
        """Counts in zone_m x zone_m cells -> (grid of p/m^2, edges)."""
        nx = max(1, int(np.ceil((self.x1 - self.x0) / self.zone_m)))
        nz = max(1, int(np.ceil((self.z1 - self.z0) / self.zone_m)))
        g = np.zeros((nz, nx))
        for x, z in zip(np.atleast_1d(X), np.atleast_1d(Z)):
            i = int((self.z1 - z) // self.zone_m); j = int((x - self.x0) // self.zone_m)
            if 0 <= i < nz and 0 <= j < nx:
                g[i, j] += 1
        return g / (self.zone_m ** 2)
