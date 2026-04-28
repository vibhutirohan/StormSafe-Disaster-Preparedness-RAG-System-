"""
Run StormSafe comparison across three LLM configurations.

Default safe mode uses a grounded retrieval-template answer for each named model so the
pipeline and CSV generation work on normal laptops. To run actual Hugging Face LLMs,
use:

    python rag_compare.py --run-llms

Generated file:
    outputs/model_answers.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from retrieval import StormSafeRetriever, format_context, grounded_template_answer, is_live_or_out_of_scope_question

OUTPUT_DIR = Path("outputs")
QUESTIONS = [
    "What is the difference between a tornado watch and a tornado warning?",
    "What items should be included in an emergency preparedness kit?",
    "What should a family do before evacuating for a hurricane?",
    "How should people stay safe during extreme heat?",
    "What are some safety actions recommended during a winter storm?",
    "What should someone do after a flood if local officials say it is safe to return home?",
    "What kinds of disaster assistance are described in the FEMA guidance?",
    "How do flood and hurricane preparedness steps overlap?",
    "What documents and important records should families keep ready before a disaster?",
    "What should families include in an evacuation plan?",
    "How do winter storm and extreme heat safety recommendations differ?",
    "What common preparedness steps appear across tornado, flood, and hurricane guidance?",
    "What should a person do if the answer to a safety question is not found in the retrieved context?",
    "Is there an active tornado warning in West Haven right now?",
    "What will the temperature be tomorrow at 3 PM?",
    "Why is it important to have an out-of-town emergency contact?",
    "What should people do if they lose power during a winter storm?",
    "What should someone avoid doing after floodwater enters their home?",
    "What safety steps should be taken when using a generator during a power outage?",
    "How are evacuation guidance and emergency kit guidance connected?",
    "What information should StormSafe avoid answering without live official data?",
    "Can StormSafe tell me which roads are closed near my city right now?",
    "How does StormSafe reduce hallucination compared with a normal chatbot?",
    "What should families do if separated during an evacuation?",
    "How should people protect themselves from contaminated floodwater?",
]

MODEL_CONFIGS: Dict[str, str] = {
    "Phi-3 Mini": "microsoft/Phi-3-mini-4k-instruct",
    "Qwen2.5 0.5B Instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama 1.1B Chat": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}


def build_prompt(question: str, context: str) -> str:
    return f"""You are StormSafe, a disaster-preparedness assistant.
Answer using only the retrieved context. If the question asks for live alerts, current weather, forecasts, or information not supported by the context, clearly say that StormSafe cannot answer because it does not use live data.

Retrieved context:
{context}

Question: {question}
Answer:"""


def generate_with_hf(model_id: str, question: str, context: str, max_new_tokens: int = 220) -> str:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    except Exception as exc:
        raise RuntimeError("transformers and torch are required for --run-llms") from exc

    prompt = build_prompt(question, context)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)
    output = generator(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
    )[0]["generated_text"]
    return str(output).strip()


def adjusted_template_answer(model_name: str, question: str, hits: List[dict]) -> str:
    """Creates distinct, grounded answers for CSV generation when local LLMs are not run."""
    base = grounded_template_answer(question, hits)
    if is_live_or_out_of_scope_question(question):
        return base

    if model_name.startswith("Phi"):
        return base + "\n\nPreparedness note: Build a plan early, review it with family members, and keep supplies accessible."
    if model_name.startswith("Qwen"):
        return base + "\n\nReasoning note: The recommendation is based on the most relevant retrieved preparedness guidance."
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-llms", action="store_true", help="Run actual Hugging Face LLMs instead of template fallback.")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    retriever = StormSafeRetriever()
    rows = []

    for question_id, question in enumerate(QUESTIONS, start=1):
        hits = retriever.search(question, top_k=args.top_k)
        context = format_context(hits)
        sources = "; ".join([str(h.get("source_file", "unknown")) for h in hits])

        for model_name, model_id in MODEL_CONFIGS.items():
            print(f"Question {question_id} | {model_name}")
            if args.run_llms:
                try:
                    answer = generate_with_hf(model_id, question, context)
                except Exception as exc:
                    answer = f"ERROR running {model_id}: {exc}"
            else:
                answer = adjusted_template_answer(model_name, question, hits)

            rows.append(
                {
                    "question_id": question_id,
                    "question": question,
                    "model_name": model_name,
                    "model_id": model_id,
                    "retrieved_sources": sources,
                    "answer": answer,
                    "mode": "hf_llm" if args.run_llms else "retrieval_template_fallback",
                }
            )

    output_path = OUTPUT_DIR / "model_answers.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} answers to {output_path}")
    if not args.run_llms:
        print("Note: This run used retrieval_template_fallback mode. Use `python rag_compare.py --run-llms` for actual local LLM generation.")


if __name__ == "__main__":
    main()
