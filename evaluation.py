import json
import re
from pathlib import Path

from langchain_ollama import ChatOllama
from ragas import EvaluationDataset, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from ragas.run_config import RunConfig

from config import LLM_MODEL, OLLAMA_BASE_URL
from rag_pipeline import REFUSAL_TEXT, embeddings, run_agent

CANDIDATE_GOLD_PATHS = [
    Path("gold_questions_new.json"),
]

REFUSAL_MARKERS = (
    "not stated in the provided",
    "not mentioned in the provided",
    "cannot be answered from the provided",
    "no relevant information found in the provided",
    "not enough information in my knowledge base",
    "does not specify",
    "does not mention",
)


def _parse_gold_payload(raw_text: str) -> list[dict]:
    data = json.loads(raw_text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("questions"), list):
        return data["questions"]
    raise ValueError("Gold file must be a JSON list or a dict with a 'questions' list.")


def load_gold():
    gold_path = next((p for p in CANDIDATE_GOLD_PATHS if p.exists()), CANDIDATE_GOLD_PATHS[-1])
    print(f"Using gold set: {gold_path}", flush=True)
    return _parse_gold_payload(gold_path.read_text(encoding="utf-8"))


def norm(s: str) -> str:
    cleaned = re.sub(r"[^\w\s']", " ", (s or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _item_question(item: dict) -> str:
    return (item.get("q") or item.get("question") or "").strip()


def _item_ref(item: dict) -> str:
    return (item.get("ref") or item.get("expected_answer") or "").strip()


def _item_expect(item: dict) -> str:
    explicit = (item.get("expect") or "").strip()
    if explicit:
        return explicit
    if item.get("category") == "unanswerable_abstain":
        return "refuse"
    return "answer"


def is_refusal_answer(ans: str, refusal_norm: str) -> bool:
    ans_norm = norm(ans)
    if refusal_norm and ans_norm.startswith(refusal_norm):
        return True
    #return len(ans_norm) < 300 and any(marker in ans_norm for marker in REFUSAL_MARKERS)
    return any(marker in ans_norm[:150] for marker in REFUSAL_MARKERS)


def is_placeholder_or_missing_ref(ref: str) -> bool:
    clean = (ref or "").strip().lower()
    if not clean:
        return True
    return clean.startswith(("not_found", "paste ", "from ", "list varieties"))


def run_layer2_routing_and_refusal(gold):
    """Evaluate answer vs. refusal vs. live-tool routing accuracy."""
    refusal_norm = norm(REFUSAL_TEXT)
    correct = total = unchecked = fallbacks = 0

    for item in gold:
        expect = _item_expect(item)
        if expect not in ("answer", "refuse", "tool_market", "tool_weather"):
            continue
        q_text = _item_question(item)
        if not q_text:
            continue

        total += 1
        res = run_agent(q_text)
        ans = res.get("answer", "")
        ans_norm = norm(ans)
        refusal_hit = is_refusal_answer(ans, refusal_norm)

        if res.get("critic_checked") is False:
            unchecked += 1
        if res.get("fallback_used") is True:
            fallbacks += 1

        trace_targets = [
            sq_target
            for step in res.get("trace", [])
            if isinstance(step, (list, tuple)) and step and step[0] == "retrieve_execute" and len(step) > 1
            for sq_target, _ in step[1]
        ]

        if expect == "refuse":
            ok = refusal_hit
        elif expect == "answer":
            ok = not refusal_hit and len(res.get("sources", [])) > 0
        elif expect == "tool_market":
            ok = not refusal_hit and ("market" in trace_targets or "mandi" in ans_norm or "price" in ans_norm)
        else:  # tool_weather
            ok = not refusal_hit and (
                "weather" in trace_targets
                or "temperature" in ans_norm
                or "rain" in ans_norm
                or "humidity" in ans_norm
            )

        correct += int(ok)
        qid = item.get("id", "")
        label = f"{qid} " if qid else ""
        critic_flag = " [UNCHECKED]" if res.get("critic_checked") is False else ""
        print(f"[{'PASS' if ok else 'FAIL'}] {label}({expect}){critic_flag} {q_text[:65]}", flush=True)

    print(
        f"\n=== LAYER 2: ROUTING & REFUSAL ACCURACY === {correct}/{total} = {correct / max(total, 1):.0%}"
        f" (unchecked={unchecked}, fallbacks={fallbacks})",
        flush=True,
    )


def run_layer3_ragas(gold, include_slow_metrics: bool = False):
    """Run RAGAS on answerable gold items that have concrete non-placeholder references."""
    judge = LangchainLLMWrapper(
        ChatOllama(
            model=LLM_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.0,
            format="json",
            num_ctx=8192,
            request_timeout=600.0,
        )
    )
    judge_emb = LangchainEmbeddingsWrapper(embeddings)
    refusal_norm = norm(REFUSAL_TEXT)

    samples = []
    for item in gold:
        if _item_expect(item) != "answer":
            continue
        q_text = _item_question(item)
        ref = _item_ref(item)
        if not q_text or is_placeholder_or_missing_ref(ref):
            continue

        print(f"Running agent for RAGAS sample: {q_text[:65]}...", flush=True)
        res = run_agent(q_text)
        ans = res.get("answer", "")
        if is_refusal_answer(ans, refusal_norm):
            print("  -> Refused; skipping from RAGAS sample list.", flush=True)
            continue

        contexts = [
            (s.get("full_text") or s.get("preview") or "")
            for s in res.get("sources", [])
            if (s.get("full_text") or s.get("preview"))
        ]
        if not contexts:
            print("  -> No contexts; skipping from RAGAS sample list.", flush=True)
            continue

        samples.append(
            SingleTurnSample(
                user_input=q_text,
                response=ans,
                retrieved_contexts=contexts,
                reference=ref,
            )
        )

    if not samples:
        print("\nSkipping RAGAS: no non-refused samples with concrete references found.", flush=True)
        return

    metrics = [Faithfulness(), LLMContextRecall()]
    if include_slow_metrics:
        metrics.extend([AnswerRelevancy(), LLMContextPrecisionWithReference()])

    print(f"\nEvaluating {len(samples)} samples with RAGAS ({len(metrics)} metrics)...", flush=True)
    dataset = EvaluationDataset(samples=samples)
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge,
        embeddings=judge_emb,
        run_config=RunConfig(timeout=600, max_workers=1),
        raise_exceptions=False,
    )
    print("\n=== LAYER 3-4: GENERATION (RAGAS) ===", flush=True)
    print(result, flush=True)

    df = result.to_pandas()
    df.to_csv("ragas_results.csv", index=False)
    print("Saved ragas_results.csv", flush=True)


if __name__ == "__main__":
    gold_items = load_gold()
    run_layer2_routing_and_refusal(gold_items)
    # Set include_slow_metrics=True once the fast pass finishes if you also want AnswerRelevancy & ContextPrecision
    run_layer3_ragas(gold_items, include_slow_metrics=False)