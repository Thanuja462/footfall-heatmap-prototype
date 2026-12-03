"""Stage 5 - Visual outputs: camera overlay, top-view map, dashboard frame."""
import numpy as np
import cv2

LOS_COLORS = {"A": (80, 175, 76), "B": (74, 195, 139), "C": (59, 235, 255),
              "D": (0, 152, 255), "E": (34, 87, 255), "F": (54, 67, 244)}  # BGR


def colorize(d, vmax, alpha_floor=0.02):
    """Density -> BGR heat + alpha mask."""
    n = np.clip(d / max(vmax, 1e-6), 0, 1)
    heat = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.clip(n * 1.6, 0, 0.75)
    alpha[n < alpha_floor] = 0
    return heat, alpha[..., None]


def blend(base, heat, alpha):
    return (base * (1 - alpha) + heat * alpha).astype(np.uint8)


class Renderer:
    def __init__(self, ground, grid, background):
        self.g, self.grid = ground, grid
        # Maps: top-view pixel -> camera pixel (inverse perspective mapping)
        vv, uu = np.mgrid[0:grid.H, 0:grid.W].astype(np.float32)
        X, Z = grid.to_ground(uu, vv)
        mx, my = ground.to_image(X, Z)
        self.bev_mx, self.bev_my = mx.astype(np.float32), my.astype(np.float32)
        # Maps: camera pixel -> top-view pixel (to paint heat on the ground in camera view)
        yy, xx = np.mgrid[0:ground.H, 0:ground.W].astype(np.float32)
        Xc, Zc = ground.to_ground(xx, yy)
        u, v = grid.to_px(Xc, Zc)
        u[yy <= ground.y_h + ground.min_dy] = -1
        self.cam_mu, self.cam_mv = u.astype(np.float32), v.astype(np.float32)
        self.bev_bg = self.top_view(background)

    def top_view(self, img):
        out = cv2.remap(img, self.bev_mx, self.bev_my, cv2.INTER_LINEAR, borderValue=(30, 30, 30))
        return out

    def ground_overlay(self, dens):
        return cv2.remap(dens, self.cam_mu, self.cam_mv, cv2.INTER_LINEAR, borderValue=0)

    def draw_grid(self, img, step_m=5):
        gr = self.grid
        for x in np.arange(np.ceil(gr.x0 / step_m) * step_m, gr.x1, step_m):
            u, _ = gr.to_px(x, 0); cv2.line(img, (int(u), 0), (int(u), gr.H), (200, 200, 200), 1)
        for z in np.arange(np.ceil(gr.z0 / step_m) * step_m, gr.z1, step_m):
            _, v = gr.to_px(0, z); cv2.line(img, (0, int(v)), (gr.W, int(v)), (200, 200, 200), 1)
            cv2.putText(img, f"{z:.0f} m", (3, int(v) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 230), 1)
        return img

    def camera_panel(self, frame, people, dens, vmax):
        ov = self.ground_overlay(dens)
        heat, a = colorize(ov, vmax)
        out = blend(frame, heat, a)
        hy = int(self.g.y_h)
        if 0 < hy < out.shape[0]:
            cv2.line(out, (0, hy), (out.shape[1], hy), (255, 255, 0), 1)
            cv2.putText(out, "estimated horizon", (5, hy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        for p in people:
            x1, y1, x2, y2 = map(int, p.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1)
            _, Z = self.g.to_ground(*p.foot)
            cv2.putText(out, f"#{p.track_id} {float(Z):.1f}m", (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        return out

    def bev_panel(self, dens, pts, ids, vmax):
        heat, a = colorize(dens, vmax)
        out = blend(self.bev_bg, heat, a)
        self.draw_grid(out)
        u, v = self.grid.to_px(*pts) if len(pts[0]) else ([], [])
        for ui, vi, i in zip(u, v, ids):
            cv2.circle(out, (int(ui), int(vi)), 4, (255, 255, 255), -1)
            cv2.circle(out, (int(ui), int(vi)), 4, (0, 0, 0), 1)
        return out

    @staticmethod
    def hud(img, lines, color=(255, 255, 255)):
        y = 18
        cv2.rectangle(img, (0, 0), (img.shape[1], 18 * len(lines) + 6), (0, 0, 0), -1)
        for t, c in lines:
            cv2.putText(img, t, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c or color, 1, cv2.LINE_AA)
            y += 18
        return img


def stack_h(a, b, height):
    def fit(x):
        s = height / x.shape[0]
        return cv2.resize(x, (int(x.shape[1] * s), height))
    return np.hstack([fit(a), fit(b)])
