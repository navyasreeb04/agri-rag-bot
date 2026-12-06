import os
import tempfile
from functools import lru_cache
from typing import Tuple

STT_MODEL_SIZE = os.getenv("STT_MODEL_SIZE", "small")
STT_DEVICE = os.getenv("STT_DEVICE", "auto")


@lru_cache(maxsize=1)
def _load_whisper():
    import torch
    from faster_whisper import WhisperModel

    device = "cuda" if (STT_DEVICE == "auto" and torch.cuda.is_available()) else STT_DEVICE
    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(STT_MODEL_SIZE, device=device, compute_type=compute_type)



def transcribe_audio_bytes(audio_bytes: bytes, suffix: str = ".wav") -> Tuple[str, str]:
    """Return (transcribed_text, detected_language_code)."""
    if not audio_bytes:
        return "", ""

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        model = _load_whisper()
        segments, info = model.transcribe(tmp_path, beam_size=5)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        lang = getattr(info, "language", "") or ""
        return text, lang
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass