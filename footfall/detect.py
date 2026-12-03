"""Stage 2 - Person detection + multi-object tracking.

Uses YOLOv8 (COCO 'person' class) with ByteTrack so every person gets a
stable ID. Unique IDs give the true footfall count (not just per-frame
counts). Each person is reduced to a 'foot point' - the bottom-centre of
the box - which is where the person touches the ground plane.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Person:
    track_id: int
    box: tuple          # x1, y1, x2, y2 (pixels, enhanced frame)
    conf: float

    @property
    def foot(self):
        x1, y1, x2, y2 = self.box
        return (0.5 * (x1 + x2), y2)

    @property
    def height(self):
        return self.box[3] - self.box[1]


class PersonTracker:
    def __init__(self, weights="weights/yolov8n.pt", conf=0.25, imgsz=640, device="cpu",
                 tracker="config/bytetrack_lowq.yaml"):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.tracker = tracker

    def __call__(self, frame):
        res = self.model.track(frame, persist=True, classes=[0], conf=self.conf,
                               imgsz=self.imgsz, device=self.device, verbose=False,
                               tracker=self.tracker)[0]
        people = []
        if res.boxes is None or len(res.boxes) == 0:
            return people
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else -np.ones(len(xyxy), int)
        for b, c, i in zip(xyxy, confs, ids):
            people.append(Person(int(i), tuple(float(v) for v in b), float(c)))
        return people
