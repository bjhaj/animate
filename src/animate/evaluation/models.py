"""GPU metrics: DINOv2 style embeddings, CLIP prompt adherence, RAFT motion + motion-compensated flicker.

Imported lazily so CPU-only machines can still run the numpy metrics.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _device(pref: str = "cuda"):
    import torch
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref in ("cuda", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Dino:
    """Image embeddings for style similarity. Pooled CLS token, L2-normalized."""

    def __init__(self, name: str = "facebook/dinov2-base", device: str = "cuda"):
        from transformers import AutoImageProcessor, AutoModel
        self.device = _device(device)
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()

    def embed(self, frames: Sequence[np.ndarray], batch: int = 32) -> np.ndarray:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(frames), batch):
                x = self.proc(images=list(frames[i:i + batch]), return_tensors="pt").to(self.device)
                e = self.model(**x).pooler_output
                out.append(torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy())
        return np.concatenate(out)


class Clip:
    def __init__(self, name: str = "openai/clip-vit-large-patch14", device: str = "cuda"):
        from transformers import CLIPModel, CLIPProcessor
        self.device = _device(device)
        self.proc = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()

    def score(self, frames: Sequence[np.ndarray], text: str) -> float:
        """Mean cosine similarity between the prompt and each frame (x100, CLIPScore-style)."""
        import torch
        with torch.no_grad():
            x = self.proc(text=[text], images=list(frames), return_tensors="pt", padding=True, truncation=True)
            x = x.to(self.device)
            o = self.model(**x)
            img = torch.nn.functional.normalize(o.image_embeds, dim=-1)
            txt = torch.nn.functional.normalize(o.text_embeds, dim=-1)
            return float((img @ txt.T).mean().item() * 100)


def style_similarity(frame_emb: np.ndarray, corpus_emb: np.ndarray, k: int = 5) -> np.ndarray:
    """Per frame: mean cosine to its k nearest corpus drawings. Higher = more like the artist's corpus."""
    sims = frame_emb @ corpus_emb.T
    k = min(k, sims.shape[1])
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)


class Raft:
    def __init__(self, device: str = "cuda"):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.device = _device(device)
        self.weights = Raft_Large_Weights.DEFAULT
        self.model = raft_large(weights=self.weights).to(self.device).eval()
        self.tf = self.weights.transforms()

    def _prep(self, frames: Sequence[np.ndarray]):
        import torch
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)  # uint8 NCHW
        h, w = x.shape[-2:]
        H, W = (h // 8) * 8, (w // 8) * 8
        return x[..., :H, :W]

    def flows(self, a: Sequence[np.ndarray], b: Sequence[np.ndarray], batch: int = 8) -> np.ndarray:
        """Flow from each a[i] to b[i], (N, 2, H, W) in pixels."""
        import torch
        A, B = self._prep(a), self._prep(b)
        out = []
        with torch.no_grad():
            for i in range(0, len(A), batch):
                x1, x2 = self.tf(A[i:i + batch], B[i:i + batch])
                out.append(self.model(x1.to(self.device), x2.to(self.device))[-1].float().cpu().numpy())
        return np.concatenate(out)

    def motion_and_flicker(self, frames: Sequence[np.ndarray], threshold: float = 0.5) -> dict:
        """motion: mean flow magnitude as % of the image diagonal.
        flicker_comp: ink change left after warping the previous frame onto the current one (line boil)."""
        import cv2

        from animate.evaluation.metrics import ink_mask, to_gray
        if len(frames) < 2:
            return {"motion": 0.0, "flicker_comp": 0.0}
        back = self.flows(frames[1:], frames[:-1])  # flow from t to t-1, for backward warping
        h, w = back.shape[-2:]
        diag = float(np.hypot(h, w))
        mags, flick = [], []
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        for t in range(1, len(frames)):
            f = back[t - 1]
            mags.append(np.hypot(f[0], f[1]).mean() / diag * 100)
            prev = to_gray(frames[t - 1])[:h, :w]
            cur = to_gray(frames[t])[:h, :w]
            warped = cv2.remap(prev, X + f[0], Y + f[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mp, mc = ink_mask(warped, threshold), ink_mask(cur, threshold)
            union = (mp | mc).sum()
            flick.append((mp ^ mc).sum() / union if union else 0.0)
        return {"motion": float(np.mean(mags)), "flicker_comp": float(np.mean(flick))}
