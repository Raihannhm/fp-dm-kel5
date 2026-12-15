from __future__ import annotations
import io
import time
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from PIL import Image, ImageOps
import torch

from src.thresholds import bank_distances

class ShapExplainer:
    def __init__(self, engine, image_size=224, blur=32):
        self.engine = engine
        self.runtime = engine.runtime
        self.image_size = int(image_size)
        self.blur = int(blur)

    def _prepare(self, image):
        return np.asarray(
            ImageOps.fit(image.convert("RGB"), (self.image_size, self.image_size),
                         method=Image.Resampling.BICUBIC), dtype=np.uint8)
    
    def _score_spec(self, record):
        rt = self.runtime
        level = record["level"]
        if level == "leaf":
            return {
                "backbone": rt["leaf_space"]["backbone"],
                "description": "negatif jarak cosine ke prototipe spesies terdekat",
                "kind": "leaf",
            }
        if level == "sub_cluster":
            node = rt["taxonomy"].nodes[int(record["node_id"])]
            return {
                "backbone": rt["route_space"]["backbone"],
                "description": f"kemiripan cosine CLIP ke prototipe kelompok {node.label}",
                "kind": "group",
                "member_classes": list(node.member_classes),
                "label": node.label,
            }
        if level in ("root", "out_of_domain"):
            return {
                "backbone": rt["leaf_space"]["backbone"],
                "description": "jarak cosine ke pusat kelas hewan",
                "kind": "root",
            }
        raise ValueError(f"level tidak dikenal: {level}")

    def _model_fn(self, spec):
        backbone = spec["backbone"]
        model, transform, device, _ = self.engine.models[backbone]
        rt = self.runtime

        def score(features):
            features = np.asarray(features, dtype=np.float32)
            if spec["kind"] == "leaf":
                distances = bank_distances(features, rt["leaf_bank"])
                return -distances.min(axis=1)
            if spec["kind"] == "group":
                idx = [rt["classes"].index(c) for c in spec["member_classes"]]
                sims = features @ rt["route_P"][idx].T
                return sims.max(axis=1)
            return 1.0 - features @ rt["root_centroid"]

        def fn(images):
            arr = np.asarray(images)
            if arr.ndim == 3:
                arr = arr[None]
            tensors = [transform(Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB"))
                       for img in arr]
            batch = torch.stack(tensors).to(device)
            with torch.no_grad():
                out = model.encode_image(batch) if hasattr(model, "encode_image") else model(batch)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                out = torch.nn.functional.normalize(out.float(), dim=1).cpu().numpy()
            return score(out).reshape(-1, 1)
        return fn

    def explain(self, image, record, max_evals=50):
        spec = self._score_spec(record)
        arr = self._prepare(image)
        fn = self._model_fn(spec)
        masker = shap.maskers.Image(f"blur({self.blur},{self.blur})", arr.shape)
        explainer = shap.Explainer(fn, masker, output_names=["skor"])
        start = time.perf_counter()
        values = explainer(arr[None], max_evals=int(max_evals))
        seconds = time.perf_counter() - start
        heat = np.asarray(values.values)
        heat = heat.sum(axis=-1).sum(axis=-1)[0] if heat.ndim == 5 else np.asarray(heat)[0]
        base = np.asarray(values.base_values).ravel()[0]
        description = self._description(record, spec, base)
        pil = self._heatmap_pil(arr, heat, description)
        return {"heatmap": pil, "description": description, "seconds": seconds,
                "base_value": float(base), "max_evals": int(max_evals)}

    def explain_path(self, image_path, max_evals=50):
        record, image = self.engine.predict_file(image_path)
        out = self.explain(image, record, max_evals=max_evals)
        out["record"] = record
        out["image_path"] = str(image_path)
        return out

    def _description(self, record, spec, base):
        return (f"SHAP ({record['level']}): {record['prediction']}\n\n"
                f"Skor: {spec['description']} (nilai dasar {base:.4f}). "
                "Area merah menaikkan skor, area biru menurunkannya.")

    def _heatmap_pil(self, arr, heat, description):
        vmax = float(np.nanmax(np.abs(heat))) or 1.0
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
        axes[0].imshow(arr)
        axes[0].set_title("Gambar masukan")
        axes[0].axis("off")
        axes[1].imshow(arr)
        image = axes[1].imshow(heat, cmap="coolwarm", norm=norm, alpha=0.55)
        axes[1].set_title("SHAP per piksel (dijumlahkan per kanal)")
        axes[1].axis("off")
        fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.02,
                     label="kontribusi terhadap skor")
        plain = description.replace("\n\n", "\n")
        fig.suptitle(plain, fontsize=9.5, wrap=True)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
