# StormSafe RAG

StormSafe is a disaster-preparedness Retrieval-Augmented Generation prototype. It retrieves relevant guidance from a curated corpus of emergency safety documents and uses local/open-source model configurations for answer comparison.

## Folder Structure

```text
stormsafe-rag/
  app.py
  build_index.py
  retrieval.py
  rag_compare.py
  evaluate_answers.py
  requirements.txt
  README.md
  data/raw/*.txt
  index/
  outputs/
  report/
  slides/
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If `faiss-cpu` fails on Windows, you can still run the project because the scripts include a NumPy retrieval fallback.

## Add Corpus Files

Place your disaster-preparedness text files inside:

```text
data/raw/
```

Example filenames:

```text
emergency_kit.txt
evacuation_guide.txt
extreme_heat_safety.txt
fema_disaster_assistance.txt
flood_safety.txt
hurricane_preparedness.txt
tornado_watch_warning.txt
winter_storm_safety.txt
```

## Build Index

```bash
python build_index.py
```

## Run App

```bash
streamlit run app.py
```

## Run Model Comparison

Basic CSV-generation mode:

```bash
python rag_compare.py
```

Actual Hugging Face model generation mode:

```bash
python rag_compare.py --run-llms
```

## Run Evaluation

```bash
python evaluate_answers.py
```

## Important Note

The default comparison mode uses a safe retrieval-template fallback so the full pipeline works on normal laptops. For the final report, manually verify `outputs/evaluation_scores.csv` and use `--run-llms` if your machine can run the local models.
