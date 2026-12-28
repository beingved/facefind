"""Face detection and alignment with MTCNN.

Works on in-memory images only: nothing a user uploads is ever written to disk.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps


@dataclass
class DetectedFace:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original-image pixels
    prob: float
    tensor: torch.Tensor  # (3, 160, 160), standardised for FaceNet

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def load_image(src: str | Path | bytes | BinaryIO | Image.Image) -> Image.Image:
    """Open an image from a path, raw bytes or file-like object, fix EXIF rotation, return RGB."""
    if isinstance(src, Image.Image):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = Image.open(io.BytesIO(src))
    else:
        img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


class FaceDetector:
    def __init__(
        self,
        image_size: int = 160,
        margin: int = 14,
        min_face_size: int = 40,
        max_side: int = 1280,
        device: str = "cpu",
    ):
        self.max_side = max_side
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            keep_all=True,
            post_process=True,
            device=torch.device(device),
        )

    def _downscale(self, img: Image.Image) -> tuple[Image.Image, float]:
        """Large phone photos make MTCNN slow; detect on a capped-size copy."""
        scale = min(1.0, self.max_side / max(img.size))
        if scale < 1.0:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
        return img, scale

    def detect(self, img: Image.Image, max_faces: int = 10, min_prob: float = 0.92) -> list[DetectedFace]:
        """Return every confident face, largest first."""
        small, scale = self._downscale(img)
        boxes, probs = self.mtcnn.detect(small)
        if boxes is None:
            return []
        keep = [i for i, p in enumerate(probs) if p is not None and p >= min_prob]
        if not keep:
            return []
        boxes, probs = boxes[keep], probs[keep]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = np.argsort(-areas)[:max_faces]
        boxes, probs = boxes[order], probs[order]

        tensors = self.mtcnn.extract(small, boxes, None)
        if tensors.dim() == 3:
            tensors = tensors.unsqueeze(0)
        return [
            DetectedFace(box=tuple(float(v) / scale for v in b), prob=float(p), tensor=t)
            for b, p, t in zip(boxes, probs, tensors)
        ]

    def detect_primary(self, img: Image.Image) -> DetectedFace | None:
        """Pick the face closest to the image centre (LFW labels the centred person)."""
        faces = self.detect(img, max_faces=10, min_prob=0.90)
        if not faces:
            return None
        cx, cy = img.width / 2, img.height / 2

        def dist(f: DetectedFace) -> float:
            x1, y1, x2, y2 = f.box
            return ((x1 + x2) / 2 - cx) ** 2 + ((y1 + y2) / 2 - cy) ** 2

        return min(faces, key=dist)
