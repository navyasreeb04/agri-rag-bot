# simple_critic.py
"""
Deterministic grounding critic. No LLM: it checks what fraction of the draft's
sentences are supported by retrieved chunks. Cannot silently return 0, cannot
fail to parse, and adds zero latency.
"""
import re


def grounding_score(draft: str, documents: list) -> float:
    if not documents:
        return 0.0

    corpus = " ".join(d.page_content.lower() for d in documents)
    corpus_tokens = set(re.findall(r"[a-z0-9]+", corpus))

    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", draft)
        if len(s.strip()) > 25
    ]
    if not sentences:
        return 1.0

    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "have",
        "recommended", "should", "apply", "using", "when", "crop",
    }
    supported = 0
    for s in sentences:
        toks = [
            t for t in re.findall(r"[a-z0-9]+", s.lower())
            if len(t) > 3 and t not in stopwords
        ]
        if not toks:
            supported += 1
            continue
        overlap = sum(1 for t in toks if t in corpus_tokens)
        if overlap / len(toks) >= 0.5:
            supported += 1
    return supported / len(sentences)


class CriticResult:
    """Minimal stand-in for the rag-critic result object so the rest of the
    pipeline (routes, UI metrics) keeps working unchanged."""

    def __init__(self, status: str, grounding_score: float):
        self.status = status
        self.grounding_score = grounding_score
        self.reasons = f"{supported_status(grounding_score)} (lexical support)"


def supported_status(score: float) -> str:
    if score >= 0.5:
        return "APPROVED"
    return "REJECTED_LOW_SUPPORT"