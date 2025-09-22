import csv
import requests
import json
from difflib import SequenceMatcher

MCP_URL = "http://127.0.0.1:8000"
# client CLI in-process unrealistic; we'll call server via CLI endpoint
CLIENT = "http://127.0.0.1:8000"


def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


def run_eval(csv_path="data/eval_queries.csv"):
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    results = []
    for r in rows:
        q = r["query_text"]
        expected_sid = r["expected_sop_ids"]
        # call sop.search
        s = requests.post(MCP_URL + "/tool/sop.search",
                          json={"query": q, "k": 5}).json()
        print(s, "------------------")
        found = [x["section_id"] for x in s["results"]]
        tool_compliance = True  # since we called the tool
        # check if expected is among found
        exact_match = expected_sid in found
        # get top excerpt similarity with expected snippet
        top_excerpt = s["results"][0]["excerpt"] if s["results"] else ""
        sim = similarity(top_excerpt.lower(),
                         r["expected_keywords"].lower())
        results.append({"query": q, "expected": expected_sid,
                       "found": found, "exact_match": exact_match, "sim": sim})
    # compute metrics
    em_rate = sum(1 for r in results if r["exact_match"]) / len(results) * 100
    avg_sim = sum(r["sim"] for r in results) / len(results)
    print("Exact-match rate %:", em_rate)
    print("Average similarity:", avg_sim)
    print("Details:", results)
    return results


if __name__ == "__main__":
    run_eval()
