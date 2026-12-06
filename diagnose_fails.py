"""Why does each gold question fail?  Run from the project folder.

    python diagnose_fails.py              # your pipeline as it is
    python diagnose_fails.py --no-critic  # same, but the critic never rejects
"""
import json
import sys
from collections import Counter
from pathlib import Path

import rag_pipeline as rp
from evaluation import _item_expect, is_refusal_answer, norm

no_critic = "--no-critic" in sys.argv
if no_critic:
    rp.GROUNDING_THRESHOLD = 0.0

data = json.loads(Path("gold_questions_new.json").read_text(encoding="utf-8"))
gold = data["questions"] if isinstance(data, dict) else data
indexed = {str(c.metadata.get("source", "")) for c in rp._chunks}

rows, counts = [], Counter()
for item in gold:
    res = rp.run_agent(item["question"])
    expect = _item_expect(item)
    refused = is_refusal_answer(res["answer"], norm(rp.REFUSAL_TEXT))
    passed = refused if expect == "refuse" else (not refused and bool(res["sources"]))
    steps = res.get("trace", [])
    names = [s[0] for s in steps]

    if passed:
        reason = "pass"
    elif expect == "refuse":
        reason = "answered_but_should_refuse"
    elif "decompose_out_of_domain" in names:
        reason = "router_said_out_of_domain"
    elif "critic_enforced_refusal" in names:
        reason = "critic_rejected"
    elif "no_docs_enforced_refusal" in names:
        reason = "no_documents"
    elif any(s[0] == "corrective" and s[1] == "abstain" for s in steps):
        reason = "corrective_abstained"
    elif res["answer"].strip() == rp.REFUSAL_TEXT:
        reason = "generator_refused"
    elif refused:
        reason = "answer_contains_refusal_phrase"
    else:
        reason = "answered_without_sources"

    src = item.get("source_doc", "")
    counts[reason] += 1
    rows.append({
        "id": item["id"],
        "reason": reason,
        "source_indexed": src in indexed,
        "source_retrieved": any(s["file"] == src for s in res["sources"]),
        "grounding": res.get("grounding"),
        "critic_steps": [s[1] for s in steps if s[0] == "critic"],
        "answer": res["answer"],
    })
    r = rows[-1]
    print(f"{r['id']} {reason:32} indexed={r['source_indexed']!s:5} "
          f"retrieved={r['source_retrieved']!s:5} critic={r['critic_steps']}", flush=True)

print("\nSummary:", dict(counts))
out = "diagnosis_no_critic.json" if no_critic else "diagnosis.json"
Path(out).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saved", out)
