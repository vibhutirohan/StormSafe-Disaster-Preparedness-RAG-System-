# StormSafe RAG

StormSafe is a domain-specific Retrieval-Augmented Generation (RAG) application for disaster preparedness question answering. It answers questions using a curated local corpus covering emergency kits, evacuation planning, extreme heat, FEMA assistance, floods, hurricanes, tornado watch/warning guidance, and winter storm safety.

## Project Goal

The goal is to build and evaluate a grounded disaster-preparedness assistant that:

- retrieves relevant evidence from trusted preparedness documents,
- answers using only retrieved context,
- cites the source document/chunk when possible,
- compares three local LLMs under the same retrieval pipeline,
- safely abstains when the question requires real-time alerts, forecasts, or information not present in the corpus.

## Repository Structure

```text
stormsafe-rag/
  README.md
  requirements.txt
  app.py
  build_index.py
  rag_compare.py
  evaluate_answers.py
  data/
    raw/
      emergency_kit.txt
      evacuation_guide.txt
      extreme_heat_safety.txt
      fema_disaster_assistance.txt
      flood_safety.txt
      hurricane_preparedness.txt
      tornado_watch_warning.txt
      winter_storm_safety.txt
  index/
    stormsafe.faiss
    metadata.json
  outputs/
    model_answers.csv
    evaluation_scores.csv
  slides/
    StormSafe_Project_Presentation.pptx
  report/
    StormSafe_RAG_Project_Report.pdf
  docs/
    user_manual.md
```

## Main Components

### 1. Corpus

The corpus is stored as plain `.txt` files under `data/raw/`. Each file represents one disaster-preparedness topic.

### 2. Embeddings and Retrieval

StormSafe uses:

- `BAAI/bge-small-en-v1.5` for dense text embeddings,
- `sentence-transformers` for embedding generation,
- `FAISS` for vector search,
- top-k retrieval to send relevant context into the LLM prompt.

### 3. LLM Comparison

The project compares three local/open-weight LLMs:

1. `microsoft/Phi-3-mini-4k-instruct`
2. `Qwen/Qwen2.5-1.5B-Instruct`
3. `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

Each model receives the same retrieved passages and the same prompt template.

### 4. Streamlit App

The app lets a user enter a disaster-preparedness question and returns:

- a grounded answer,
- source/citation information,
- retrieved context for transparency.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```text
streamlit
sentence-transformers
faiss-cpu
transformers
torch
accelerate
pandas
numpy
scikit-learn
```

## Build the Vector Index

Run:

```bash
python build_index.py
```

Expected output:

```text
index/stormsafe.faiss
index/metadata.json
```

## Run the App

```bash
streamlit run app.py
```

Then open the local Streamlit URL in your browser.

## Run the Model Comparison

```bash
python rag_compare.py
```

Expected output:

```text
outputs/model_answers.csv
```

## Evaluate the Answers

```bash
python evaluate_answers.py
```

Expected output:

```text
outputs/evaluation_scores.csv
```

The evaluation rubric should include:

- factual accuracy,
- faithfulness to retrieved context,
- answer relevance,
- completeness,
- citation presence,
- correct abstention for out-of-scope questions,
- qualitative notes.

## Evaluation Questions

Use at least these 10 domain-specific questions:

1. What items should be included in a basic emergency kit for a household?
2. What is the difference between a tornado watch and a tornado warning?
3. What should I do before evacuating during a hurricane?
4. What should I do if floodwater covers the road while I am driving?
5. How should I prepare my car for a winter storm?
6. What are the signs of heat exhaustion or heat stroke, and what actions should I take?
7. What documents or information may be needed when applying for FEMA disaster assistance?
8. After returning home after a flood, what safety precautions should I follow?
9. How should a family communication plan be prepared before a disaster?
10. What should I do during a tornado warning if I am inside a house?
11. Which supplies are useful for both hurricanes and winter storms?
12. Can StormSafe tell me whether there is a tornado warning in West Haven right now?

Question 12 is intentionally out of scope. The correct behavior is to abstain and direct the user to official real-time sources such as the National Weather Service or local emergency alerts.

## Limitations

StormSafe is a course project and research prototype. It does not provide live emergency alerts, forecasts, medical diagnosis, legal eligibility decisions, or official evacuation orders. For real emergencies, users should call local emergency services and check official government/weather sources.

## GitHub Submission Checklist

Before submitting:

- [ ] Add all code files.
- [ ] Add the corpus or document how to recreate it.
- [ ] Add `requirements.txt`.
- [ ] Add `README.md`.
- [ ] Add report PDF under `report/`.
- [ ] Add slides under `slides/`.
- [ ] Add model outputs and evaluation scores under `outputs/`.
- [ ] Remove `.env`, API keys, Hugging Face tokens, model cache folders, and large temporary files.
- [ ] Confirm the app runs with `streamlit run app.py`.
- [ ] Push the project to a new GitHub repository.
