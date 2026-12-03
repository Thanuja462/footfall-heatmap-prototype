"""Stage 1 - Low-quality frame enhancement.

CCTV feeds are often low resolution, noisy, blurred and heavily compressed.
Restoration that is chosen by experiment (see report, "Enhancement study"):

  1. Non-local-means denoising on the small source frame - removes sensor
     noise and JPEG/H.264 block artefacts without smearing body outlines.
  2. Bicubic upscaling to 640 px width so people cover enough pixels.

Measured on our degraded CSE-department CCTV clip against the original 1080p clip
(people detected per frame, as % of the original):
  no enhancement               -> 43%, mean error 5.3 people/frame
  CLAHE contrast boost         -> 31%  (contrast boost amplifies compression noise)
  gamma correction             -> 34%
  NLM (h=8) + upscale          -> 72%, mean error 2.9 people/frame   <- default

Contrast boosting (CLAHE) is kept as an option for very dark / night
footage only, and is OFF by default.
"""
import cv2
import numpy as np


class FrameEnhancer:
    def __init__(self, target_width=640, denoise_h=8, clahe=False, clahe_clip=2.0):
        self.target_width = target_width
        self.denoise_h = denoise_h
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)) if clahe else None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.denoise_h:
            frame = cv2.fastNlMeansDenoisingColored(frame, None, self.denoise_h, self.denoise_h, 5, 15)
        h, w = frame.shape[:2]
        if w < self.target_width:
            s = self.target_width / w
            frame = cv2.resize(frame, (self.target_width, int(round(h * s))), interpolation=cv2.INTER_CUBIC)
        if self.clahe is not None:
            l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
            frame = cv2.cvtColor(cv2.merge([self.clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)
        return frame
