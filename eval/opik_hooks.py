import os
import json
import time
import requests
import csv
from difflib import SequenceMatcher
from sop_client.cli import respond_to_query

LOG_DIR = "eval/logs"
os.makedirs(LOG_DIR, exist_ok=True)


def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


class OpikLogger:
    def __init__(self, run_name: str):
        ts = time.strftime("%Y%m%d-%H%M%S")
        self.filepath = os.path.join(LOG_DIR, f"{run_name}_{ts}.jsonl")
        self.f = open(self.filepath, "w", encoding="utf-8")
        print(f"[OpikLogger] Logging run to {self.filepath}")

    def log_event(self, event_type: str, data: dict):
        record = {"ts": time.time(), "event": event_type, "data": data}
        self.f.write(json.dumps(record) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def run_with_hooks(query: str, expected_sid: str = None, expected_snippet: str = None, run_name="eval"):
    logger = OpikLogger(run_name)

    # --- Step 1: Query pipeline
    result = respond_to_query(query)

    # --- Log raw results
    logger.log_event("query", {"query": query})
    logger.log_event("search_results", result["search"])
    logger.log_event("llm_answer", {"answer": result["answer"]})
    logger.log_event("citation_validation", result["validate"])

    # --- Step 2: Metrics
    found_sids = [r["section_id"] for r in result["search"]["results"]]
    metrics = {}

    if expected_sid:
        metrics["exact_match"] = expected_sid in found_sids
    if expected_snippet:
        top_excerpt = result["search"]["results"][0]["excerpt"] if result["search"]["results"] else ""
        metrics["similarity"] = similarity(
            top_excerpt.lower(), expected_snippet.lower())
    if "coverage_pct" in result["validate"]:
        metrics["citation_coverage"] = result["validate"]["coverage_pct"]

    logger.log_event("metrics", metrics)
    logger.close()

    return result, metrics


def run_batch_eval(csv_path="data/eval_queries.csv", run_name="batch_eval"):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    all_metrics = []
    for r in rows:
        q = r["query"]
        expected_sid = r["expected_section_id"]
        expected_snippet = r["expected_answer_snippet"]

        print(f"\n=== Running query: {q} ===")
        result, metrics = run_with_hooks(
            q, expected_sid, expected_snippet, run_name)
        all_metrics.append(metrics)

    # Aggregate
    em_rate = sum(1 for m in all_metrics if m.get(
        "exact_match")) / len(all_metrics) * 100
    avg_sim = sum(m.get("similarity", 0)
                  for m in all_metrics) / len(all_metrics)
    avg_cov = sum(m.get("citation_coverage", 0)
                  for m in all_metrics) / len(all_metrics)

    print("\n=== Aggregate Metrics ===")
    print(f"Exact Match Rate: {em_rate:.1f}%")
    print(f"Avg Similarity: {avg_sim:.2f}")
    print(f"Avg Citation Coverage: {avg_cov:.1f}%")


if __name__ == "__main__":
    run_batch_eval()
