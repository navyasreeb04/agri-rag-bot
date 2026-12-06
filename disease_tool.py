import base64
import io
import os
from functools import lru_cache
from typing import Tuple
import torch

from langchain.tools import tool

PRIMARY_MODEL_ID = os.getenv("CROP_DOCTOR_MODEL", "wambugu71/crop_leaf_diseases_vit")
BACKUP_MODELS = [
    PRIMARY_MODEL_ID,
    "linkanjarad/MobNetv2.0-PlantDiseases-7025100",
    "Diginsa/Plant-Disease-Detection-Project",
]
BLUR_LAPLACIAN_THRESHOLD = float(os.getenv("BLUR_THRESHOLD", "85.0"))
CONFIDENCE_THRESHOLD = float(os.getenv("CROP_DOCTOR_CONF_THRESHOLD", "0.60"))
MIN_TOP2_MARGIN = float(os.getenv("CROP_DOCTOR_MIN_MARGIN", "0.15"))

_model = None
_processor = None
_loaded_model_id = ""
_last_load_error = ""


@lru_cache(maxsize=1)
def _load_model() -> bool:
    global _model, _processor, _loaded_model_id, _last_load_error
    try:
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except Exception as e:
        _last_load_error = f"transformers import failed: {e}"
        print(f"[Crop Doctor] {_last_load_error}", flush=True)
        return False

    seen = set()
    for mid in BACKUP_MODELS:
        if not mid or mid in seen:
            continue
        seen.add(mid)
        try:
            _processor = AutoImageProcessor.from_pretrained(mid)
            _model = AutoModelForImageClassification.from_pretrained(mid)
            _model.eval()
            _device = "cuda" if torch.cuda.is_available() else "cpu"
            _model.to(_device)
            _loaded_model_id = mid
            print(f"[Crop Doctor] Loaded classifier: {mid}", flush=True)
            return True
        except Exception as e:
            _last_load_error = f"{mid}: {e}"
            print(f"[Crop Doctor] Failed loading {mid}: {e}", flush=True)
    return False


def _sharpness_check(image_bytes: bytes) -> Tuple[bool, float]:
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return False, 0.0
        score = float(cv2.Laplacian(img, cv2.CV_64F).var())
        return score >= BLUR_LAPLACIAN_THRESHOLD, score
    except Exception:
        return True, -1.0


def _classify_with_cnn(image_bytes: bytes) -> str:
    import torch
    from PIL import Image

    sharp, blur_var = _sharpness_check(image_bytes)
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = _processor(images=img, return_tensors="pt")
    inputs = {k: v.to(next(_model.parameters()).device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = _model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    top = torch.topk(probs, k=min(3, probs.shape[-1]))
    top_probs = top.values.tolist()
    labels = [_model.config.id2label[i.item()] for i in top.indices]
    scores = [f"{p:.0%}" for p in top_probs]

    top1_prob = float(top_probs[0]) if top_probs else 0.0
    top2_prob = float(top_probs[1]) if len(top_probs) > 1 else 0.0
    margin = top1_prob - top2_prob

    meets_conf = top1_prob >= CONFIDENCE_THRESHOLD
    meets_margin = (len(top_probs) == 1) or (margin >= MIN_TOP2_MARGIN)
    is_confident = meets_conf and meets_margin

    raw_top = labels[0]
    if "___" in raw_top:
        plant, condition_raw = raw_top.split("___", 1)
    elif "__" in raw_top:
        plant, condition_raw = raw_top.split("__", 1)
    else:
        plant, condition_raw = "Crop", raw_top

    plant = plant.replace("_", " ").strip()
    condition_clean = condition_raw.replace("_", " ").strip()
    is_healthy = "healthy" in condition_clean.lower()
    condition = "Healthy / No clear foliar disease detected" if is_healthy else condition_clean

    alt_text = ", ".join(
        f"{lbl.replace('___', ' - ').replace('_', ' ')} ({sc})" for lbl, sc in zip(labels[1:], scores[1:])
    )

    warnings = []
    if not sharp:
        warnings.append(
            f"Image sharpness warning (Laplacian variance {blur_var:.1f} < {BLUR_LAPLACIAN_THRESHOLD:.0f}): photo looks slightly blurry."
        )
    if not meets_conf:
        warnings.append(
            f"Confidence {top1_prob:.0%} is below threshold {CONFIDENCE_THRESHOLD:.0%}."
        )
    if not meets_margin:
        warnings.append(
            f"Top-1 vs top-2 margin ({margin:.0%}) is below {MIN_TOP2_MARGIN:.0%}."
        )

    status_line = "STATUS: OK" if is_confident else "STATUS: LOW_CONFIDENCE"
    conf_status = "HIGH" if is_confident else "LOW"
    advisory = (
        f"{' '.join(warnings)} "
        if warnings
        else ""
    ) + (
        "Tentative/low-confidence CNN screening; verify symptoms or upload a closer single-leaf image before acting. "
        if not is_confident
        else "Preliminary CNN screening only; confirm with a local agriculture officer before spraying."
    )

    return "\n".join([
        status_line,
        f"CONFIDENCE_STATUS: {conf_status}",
        f"CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD:.0%}",
        f"MODEL: {_loaded_model_id}",
        f"DETECTED_CROP: {plant}",
        f"PREDICTED_CONDITION: {condition}",
        f"CONFIDENCE: {scores[0]}",
        f"TOP2_MARGIN: {margin:.0%}",
        f"ALTERNATIVES: {alt_text or 'None'}",
        f"SEARCH_TERMS: {plant} {condition if not is_healthy else 'disease management'}",
        f"ADVISORY_NOTE: {advisory}",
    ])


@tool
def diagnose_image(filename: str, image_summary: str = "", image_bytes_b64: str = "") -> str:
    """Run first on uploaded crop/leaf images to detect crop and disease before manual retrieval."""
    image_bytes = base64.b64decode(image_bytes_b64) if image_bytes_b64 else b""
    if not image_bytes:
        return (
            "STATUS: NO_IMAGE\n"
            f"DETAIL: No image bytes received for '{filename}'."
        )
    if not _load_model():
        return (
            "STATUS: UNAVAILABLE\n"
            f"DETAIL: Classifier weights unavailable ({_last_load_error})."
        )
    try:
        return _classify_with_cnn(image_bytes)
    except Exception as e:
        return f"STATUS: ERROR\nDETAIL: Crop Doctor failed to analyze '{filename}': {e}"