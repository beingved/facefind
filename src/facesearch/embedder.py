"""512-d face embeddings from FaceNet (InceptionResNetV1)."""
from __future__ import annotations

import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

# Same architecture, two different training sets. Labelled honestly: neither is a MobileNet.
BACKBONES: dict[str, str] = {
    "vggface2": "FaceNet InceptionResNetV1, trained on VGGFace2 (3.3M images)",
    "casia-webface": "FaceNet InceptionResNetV1, trained on CASIA-WebFace (0.5M images)",
}


class FaceEmbedder:
    def __init__(self, weights: str = "vggface2", device: str = "cpu"):
        if weights not in BACKBONES:
            raise ValueError(f"Unknown weights '{weights}'. Choose from {list(BACKBONES)}")
        self.weights = weights
        self.device = torch.device(device)
        self.model = InceptionResnetV1(pretrained=weights, device=self.device).eval()

    @torch.inference_mode()
    def embed(self, faces: torch.Tensor | list[torch.Tensor], batch_size: int = 64) -> np.ndarray:
        """faces: (N, 3, 160, 160) tensor or list of (3, 160, 160). Returns (N, 512) unit vectors."""
        if isinstance(faces, list):
            if not faces:
                return np.zeros((0, 512), dtype=np.float32)
            faces = torch.stack(faces)
        if faces.dim() == 3:
            faces = faces.unsqueeze(0)
        out = []
        for i in range(0, len(faces), batch_size):
            out.append(self.model(faces[i : i + batch_size].to(self.device)).cpu().numpy())
        emb = np.concatenate(out).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
        return emb
