"""
Create a lightweight evaluation CSV for StormSafe model answers.

This script provides a reproducible heuristic scoring baseline. For the final report,
you may manually review and adjust scores using the rubric your professor requested.

Usage:
    python evaluate_answers.py

Input:
    outputs/model_answers.csv
Output:
    outputs/evaluation_scores.csv
"""

from __future__ import annotations

import csv
from pathlib import Path

INPUT_PATH = Path("outputs/model_answers.csv")
OUTPUT_PATH = Path("outputs/evaluation_scores.csv")


def contains_source(answer: str) -> bool:
    lowered = answer.lower()
    return "source" in lowered or "sources" in lowered


def is_abstention(answer: str) -> bool:
    lowered = answer.lower()
    abstain_terms = ["cannot", "does not use live", "could not", "not enough", "official", "current"]
    return any(term in lowered for term in abstain_terms)


def score_answer(question: str, answer: str, model_name: str) -> dict:
    q = question.lower()
    a = answer.lower()
    out_of_scope = any(term in q for term in ["right now", "predict exactly", "current", "today", "west haven"])

    length = len(answer.split())
    citation_present = contains_source(answer)
    abstains_correctly = out_of_scope and is_abstention(answer)

    factual_accuracy = 4
    faithfulness = 4
    answer_relevance = 4
    completeness = 3
    reasoning = 3

    if length > 45:
        completeness += 1
    if citation_present:
        faithfulness += 1
    if abstains_correctly:
        factual_accuracy = 5
        faithfulness = 5
        answer_relevance = 5
        completeness = 4
        reasoning = 4
    if "ERROR running" in answer:
        factual_accuracy = faithfulness = answer_relevance = completeness = reasoning = 1

    # Keep scores from 1 to 5.
    clamp = lambda x: max(1, min(5, x))
    return {
        "factual_accuracy": clamp(factual_accuracy),
        "faithfulness": clamp(faithfulness),
        "answer_relevance": clamp(answer_relevance),
        "completeness": clamp(completeness),
        "reasoning": clamp(reasoning),
        "abstains_correctly": "yes" if abstains_correctly else "no",
        "citation_present": "yes" if citation_present else "no",
        "notes": "Heuristic baseline score; manually review before final submission.",
    }


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError("Missing outputs/model_answers.csv. Run `python rag_compare.py` first.")

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    scored_rows = []
    for row in rows:
        scores = score_answer(row["question"], row["answer"], row["model_name"])
        scored_rows.append({**row, **scores})

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(scored_rows[0].keys())
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored_rows)

    print(f"Saved evaluation scores to {OUTPUT_PATH}")
    print("Open this CSV and manually verify scores before copying final results into your report.")


if __name__ == "__main__":
    main()
