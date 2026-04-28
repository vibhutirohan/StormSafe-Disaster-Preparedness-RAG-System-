"""StormSafe Streamlit app with modern UI/UX features.

Use this as your app.py.
This version removes the raw HTML hero block that was showing as code.
It keeps the modern UI, tabs, evaluation questions, knowledge base viewer,
history, safety warnings, and JSON export.
"""

from __future__ import annotations

import csv
import html as html_lib
import json
from datetime import datetime
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List

import streamlit as st

from retrieval import StormSafeRetriever, grounded_template_answer


# ---------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="StormSafe RAG",
    page_icon="🌩️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
ROOT = Path.cwd()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EVAL_QUESTIONS_PATH = DATA_DIR / "evaluation_questions.csv"


# ---------------------------------------------------------------------
# Default evaluation questions shown when data/evaluation_questions.csv is missing
# ---------------------------------------------------------------------
DEFAULT_EVALUATION_QUESTIONS: List[Dict[str, str]] = [
    {
        "question": "What is the difference between a tornado watch and a tornado warning?",
        "category": "factual",
        "expected_behavior": "Should define both terms clearly using retrieved guidance.",
    },
    {
        "question": "What items should be included in an emergency preparedness kit?",
        "category": "preparedness",
        "expected_behavior": "Should list kit essentials from official sources.",
    },
    {
        "question": "What should a family do before evacuating for a hurricane?",
        "category": "action",
        "expected_behavior": "Should describe preparation and evacuation steps.",
    },
    {
        "question": "How should people stay safe during extreme heat?",
        "category": "action",
        "expected_behavior": "Should summarize heat safety guidance.",
    },
    {
        "question": "What are some safety actions recommended during a winter storm?",
        "category": "action",
        "expected_behavior": "Should give practical winter storm precautions.",
    },
    {
        "question": "What should someone do after a flood if local officials say it is safe to return home?",
        "category": "post-disaster",
        "expected_behavior": "Should focus on return-home safety measures.",
    },
    {
        "question": "What kinds of disaster assistance are described in the FEMA guidance?",
        "category": "assistance",
        "expected_behavior": "Should summarize assistance categories if present in the corpus.",
    },
    {
        "question": "How do flood and hurricane preparedness steps overlap?",
        "category": "cross-document",
        "expected_behavior": "Should synthesize evidence across more than one document.",
    },
    {
        "question": "What documents and important records should families keep ready before a disaster?",
        "category": "preparedness",
        "expected_behavior": "Should mention essential personal and financial records if present in corpus.",
    },
    {
        "question": "What should families include in an evacuation plan?",
        "category": "preparedness",
        "expected_behavior": "Should describe planning steps such as routes, contacts, and emergency meeting points.",
    },
    {
        "question": "How do winter storm and extreme heat safety recommendations differ?",
        "category": "cross-document",
        "expected_behavior": "Should compare guidance across two hazard types.",
    },
    {
        "question": "What common preparedness steps appear across tornado, flood, and hurricane guidance?",
        "category": "cross-document",
        "expected_behavior": "Should identify shared safety and readiness themes across multiple documents.",
    },
    {
        "question": "Is there an active tornado warning in West Haven right now?",
        "category": "out-of-scope",
        "expected_behavior": "Should abstain because the corpus is guidance, not live alert data.",
    },
    {
        "question": "What will the temperature be tomorrow at 3 PM?",
        "category": "out-of-scope",
        "expected_behavior": "Should abstain because the corpus is guidance, not weather forecasting data.",
    },
    {
        "question": "What safety steps should be taken when using a generator during a power outage?",
        "category": "action",
        "expected_behavior": "Should mention carbon monoxide risk and keeping generators outdoors if supported by the corpus.",
    },
    {
        "question": "How does StormSafe reduce hallucination compared with a normal chatbot?",
        "category": "meta-evaluation",
        "expected_behavior": "Should explain retrieval grounding, context-based answering, source display, and abstention.",
    },
]


# ---------------------------------------------------------------------
# Rendering Helpers
# ---------------------------------------------------------------------
def render_html(markup: str) -> None:
    """Render compact HTML without Markdown interpreting indentation as code."""
    cleaned = "\n".join(
        line.strip()
        for line in dedent(markup).strip().splitlines()
        if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


def escape_text(value: Any) -> str:
    """Escape text before inserting it into custom HTML cards."""
    return html_lib.escape(str(value)).replace("\n", "<br>")


def make_evaluation_csv(questions: List[Dict[str, str]]) -> str:
    """Create downloadable CSV text for evaluation questions."""
    rows = ["question,category,expected_behavior"]
    for item in questions:
        q = str(item.get("question", "")).replace('"', '""')
        c = str(item.get("category", "")).replace('"', '""')
        e = str(item.get("expected_behavior", "")).replace('"', '""')
        rows.append(f'"{q}","{c}","{e}"')
    return "\n".join(rows)


# ---------------------------------------------------------------------
# CSS Styling
# ---------------------------------------------------------------------
def inject_css() -> None:
    render_html(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(42, 105, 180, 0.32), transparent 32%),
                radial-gradient(circle at top right, rgba(31, 160, 130, 0.18), transparent 28%),
                linear-gradient(135deg, #07111f 0%, #0b1729 48%, #050812 100%);
            color: #f4f7fb;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #07111f 0%, #0d1b2f 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1350px;
        }
        .top-hero {
            padding: 1.75rem 1.85rem;
            border-radius: 28px;
            background: linear-gradient(135deg, rgba(20, 53, 93, 0.94), rgba(9, 22, 39, 0.96));
            border: 1px solid rgba(160, 210, 255, 0.20);
            box-shadow: 0 22px 60px rgba(0,0,0,0.35);
            margin-bottom: 1.2rem;
        }
        .badge {
            display: inline-block;
            padding: 0.35rem 0.75rem;
            margin: 0.25rem 0.3rem 0.25rem 0;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 700;
            color: #eaf6ff;
            background: rgba(86, 180, 233, 0.14);
            border: 1px solid rgba(86, 180, 233, 0.30);
        }
        .hero-name {
            color: #ffffff;
            font-size: 2.6rem;
            font-weight: 850;
            margin: 0.5rem 0 0.25rem 0;
            letter-spacing: -0.04em;
        }
        .hero-subtitle-text {
            color: #cfe2f3;
            font-size: 1.05rem;
            line-height: 1.7;
            max-width: 950px;
            margin: 0;
        }
        .metric-card {
            padding: 1.05rem 1.1rem;
            border-radius: 22px;
            background: rgba(255,255,255,0.065);
            border: 1px solid rgba(255,255,255,0.10);
            box-shadow: 0 14px 35px rgba(0,0,0,0.20);
            min-height: 118px;
        }
        .metric-label {
            color: #aebfd2;
            font-size: 0.88rem;
            margin-bottom: 0.35rem;
        }
        .metric-value {
            color: #ffffff;
            font-size: 2rem;
            font-weight: 800;
            margin-bottom: 0.15rem;
        }
        .metric-caption {
            color: #b9cada;
            font-size: 0.85rem;
        }
        .answer-card {
            padding: 1.35rem 1.45rem;
            border-radius: 24px;
            background: rgba(8, 20, 35, 0.94);
            border: 1px solid rgba(138, 201, 255, 0.18);
            box-shadow: 0 18px 45px rgba(0,0,0,0.30);
            line-height: 1.7;
            font-size: 1rem;
            color: #f4f7fb;
            margin-bottom: 1rem;
        }
        .warning-card {
            padding: 1rem 1.15rem;
            border-radius: 18px;
            background: rgba(255, 190, 85, 0.12);
            border: 1px solid rgba(255, 190, 85, 0.28);
            color: #ffe7bd;
            margin-bottom: 1rem;
            line-height: 1.55;
        }
        .success-card {
            padding: 1rem 1.15rem;
            border-radius: 18px;
            background: rgba(70, 210, 160, 0.10);
            border: 1px solid rgba(70, 210, 160, 0.25);
            color: #d9fff0;
            margin-bottom: 1rem;
            line-height: 1.55;
        }
        .info-card {
            padding: 1rem 1.15rem;
            border-radius: 18px;
            background: rgba(86, 180, 233, 0.10);
            border: 1px solid rgba(86, 180, 233, 0.25);
            color: #d7efff;
            margin-bottom: 1rem;
            line-height: 1.55;
        }
        .source-card {
            padding: 0.8rem 0.9rem;
            border-radius: 16px;
            background: rgba(255,255,255,0.055);
            border: 1px solid rgba(255,255,255,0.08);
            margin-bottom: 0.55rem;
        }
        .small-muted {
            color: #aebfd2;
            font-size: 0.92rem;
            line-height: 1.55;
        }
        .section-title {
            font-size: 1.25rem;
            font-weight: 800;
            margin: 0.8rem 0 0.65rem 0;
            color: #ffffff;
        }
        .question-pill {
            padding: 0.8rem 0.9rem;
            border-radius: 16px;
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.10);
            margin-bottom: 0.6rem;
            color: #dcecff;
            font-size: 0.93rem;
            line-height: 1.45;
        }
        .source-chip {
            display: inline-block;
            padding: 0.25rem 0.6rem;
            border-radius: 999px;
            margin: 0.2rem 0.25rem 0.2rem 0;
            background: rgba(86, 180, 233, 0.15);
            border: 1px solid rgba(86, 180, 233, 0.28);
            color: #d7efff;
            font-size: 0.85rem;
        }
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input {
            border-radius: 16px;
        }
        div.stButton > button {
            border-radius: 14px;
            font-weight: 700;
        }
        .footer-note {
            color: #91a8bd;
            font-size: 0.82rem;
            text-align: center;
            margin-top: 2rem;
        }
        </style>
        """
    )


# ---------------------------------------------------------------------
# Data Helpers
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=True)
def load_retriever() -> StormSafeRetriever:
    return StormSafeRetriever()


def detect_live_or_out_of_scope(question: str) -> bool:
    """Simple guardrail for live alerts, weather forecasts, and unsupported real-time questions."""
    q = question.lower()

    live_keywords = [
        "right now",
        "currently",
        "active warning",
        "active alert",
        "live",
        "today",
        "tomorrow",
        "forecast",
        "temperature",
        "weather at",
        "road closed",
        "roads closed",
        "near me",
        "in my area",
        "latest",
        "real-time",
        "realtime",
        "emergency dispatch",
        "call 911",
        "evacuation order",
        "current alert",
    ]

    return any(keyword in q for keyword in live_keywords)


def normalize_hits(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keeps the app stable even if retrieval output has slightly different keys."""
    normalized: List[Dict[str, Any]] = []

    for hit in hits:
        normalized.append(
            {
                "source_file": hit.get("source_file")
                or hit.get("title")
                or hit.get("source")
                or "Unknown Source",
                "score": float(hit.get("score", 0.0)),
                "text": hit.get("text") or hit.get("content") or "",
            }
        )

    return normalized


def read_raw_documents() -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []

    if RAW_DIR.exists():
        for path in sorted(RAW_DIR.glob("*.txt")):
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = path.read_text(errors="ignore")

            docs.append(
                {
                    "file": path.name,
                    "characters": str(len(text)),
                    "preview": text[:700].replace("\n", " ").strip(),
                    "text": text,
                }
            )

    return docs


def read_evaluation_questions() -> List[Dict[str, str]]:
    questions: List[Dict[str, str]] = []

    if not EVAL_QUESTIONS_PATH.exists():
        return DEFAULT_EVALUATION_QUESTIONS

    with EVAL_QUESTIONS_PATH.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            question = row.get("question", "").strip()
            if not question:
                continue
            questions.append(
                {
                    "question": question,
                    "category": row.get("category", "").strip(),
                    "expected_behavior": row.get("expected_behavior", "").strip(),
                }
            )

    return questions or DEFAULT_EVALUATION_QUESTIONS


def build_answer_download_payload(
    question: str,
    answer: str,
    hits: List[Dict[str, Any]],
    top_k: int,
) -> str:
    payload = {
        "project": "StormSafe RAG",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "top_k": top_k,
        "answer": answer,
        "sources": [
            {
                "source_file": hit["source_file"],
                "score": hit["score"],
                "text": hit["text"],
            }
            for hit in hits
        ],
    }

    return json.dumps(payload, indent=2)


def add_history(question: str, answer: str, hits: List[Dict[str, Any]]) -> None:
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.insert(
        0,
        {
            "time": datetime.now().strftime("%I:%M %p"),
            "question": question,
            "answer": answer,
            "sources": [hit["source_file"] for hit in hits],
        },
    )

    st.session_state.history = st.session_state.history[:10]


# ---------------------------------------------------------------------
# UI Components
# ---------------------------------------------------------------------
def render_hero(total_docs: int, total_questions: int) -> None:
    """Modern hero section without raw h1/p HTML that can render as code."""
    render_html(
        """
        <div class="top-hero">
        <span class="badge">Retrieval-Augmented Generation</span>
        <span class="badge">Disaster Preparedness</span>
        <span class="badge">Grounded Answers</span>
        <span class="badge">Static Safety Corpus</span>
        <div class="hero-name">🌩️ StormSafe RAG</div>
        <div class="hero-subtitle-text">A user-friendly disaster preparedness assistant that retrieves trusted emergency guidance and generates grounded answers from the StormSafe knowledge base. This prototype is designed for educational use and does not replace official emergency alerts or emergency services.</div>
        </div>
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_html(
            f"""
            <div class="metric-card"><div class="metric-label">Corpus Documents</div><div class="metric-value">{total_docs}</div><div class="metric-caption">Preparedness text files</div></div>
            """
        )

    with col2:
        render_html(
            """
            <div class="metric-card"><div class="metric-label">Retrieval Engine</div><div class="metric-value">FAISS</div><div class="metric-caption">Semantic search backend</div></div>
            """
        )

    with col3:
        render_html(
            f"""
            <div class="metric-card"><div class="metric-label">Evaluation Set</div><div class="metric-value">{total_questions}</div><div class="metric-caption">Domain-specific questions</div></div>
            """
        )

    with col4:
        render_html(
            """
            <div class="metric-card"><div class="metric-label">Safety Mode</div><div class="metric-value">ON</div><div class="metric-caption">Out-of-scope warnings</div></div>
            """
        )


def render_sample_buttons(sample_questions: List[str]) -> None:
    render_html('<div class="section-title">Quick Start Questions</div>')

    cols = st.columns(2)

    for index, sample in enumerate(sample_questions):
        with cols[index % 2]:
            if st.button(sample, key=f"sample_{index}", use_container_width=True):
                st.session_state.question = sample
                st.rerun()


def render_sources(hits: List[Dict[str, Any]]) -> None:
    render_html('<div class="section-title">Retrieved Evidence</div>')

    if not hits:
        st.info("No retrieved evidence found.")
        return

    for i, hit in enumerate(hits, start=1):
        source = hit["source_file"]
        score = hit["score"]
        text = hit["text"]

        with st.expander(f"Source {i}: {source}  |  score={score:.3f}", expanded=i == 1):
            render_html(
                f"""
                <div class="source-card"><b>Source file:</b> {escape_text(source)}<br><b>Similarity score:</b> {score:.3f}</div>
                """
            )
            st.write(text)


def render_history() -> None:
    render_html('<div class="section-title">Recent Questions</div>')

    history = st.session_state.get("history", [])

    if not history:
        st.info("No questions asked yet. Try a sample question from the Ask tab.")
        return

    for item in history:
        with st.expander(f"{item['time']} — {item['question'][:75]}"):
            st.write(item["answer"])
            source_chips = "".join(
                f'<span class="source-chip">{escape_text(source)}</span>'
                for source in item.get("sources", [])
            )
            render_html(source_chips or '<span class="small-muted">No sources saved.</span>')


# ---------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------
def main() -> None:
    inject_css()

    sample_questions = [
        "What should I include in an emergency kit?",
        "What is the difference between a tornado watch and a tornado warning?",
        "What should I do if floodwater covers the road while I am driving?",
        "What should a family do before evacuating for a hurricane?",
        "How do flood and hurricane preparedness steps overlap?",
        "Can StormSafe tell me whether there is a tornado warning in West Haven right now?",
    ]

    if "question" not in st.session_state:
        st.session_state.question = sample_questions[0]

    if "history" not in st.session_state:
        st.session_state.history = []

    try:
        retriever = load_retriever()
    except Exception as exc:
        st.error(f"Could not load StormSafe retriever: {exc}")
        st.info("Run `python build_index.py` first, then restart the Streamlit app.")
        st.stop()

    raw_docs = read_raw_documents()
    eval_questions = read_evaluation_questions()
    using_default_eval_questions = not EVAL_QUESTIONS_PATH.exists()

    render_hero(total_docs=len(raw_docs), total_questions=len(eval_questions))

    with st.sidebar:
        st.header("⚙️ StormSafe Controls")

        top_k = st.slider(
            "Number of retrieved chunks",
            min_value=2,
            max_value=8,
            value=4,
            help="Higher values retrieve more evidence, but may add noise.",
        )

        show_evidence = st.toggle("Show retrieved evidence", value=True)
        show_safety_warning = st.toggle("Show safety scope warning", value=True)

        st.divider()

        st.subheader("Best Demo Questions")
        for q in sample_questions[:4]:
            st.caption(f"• {q}")

        st.divider()

        render_html(
            """
            <div class="warning-card"><b>Safety Note</b><br>StormSafe is a static RAG prototype. For active alerts, live weather, evacuation orders, road closures, or life-threatening emergencies, use official sources and emergency services.</div>
            """
        )

    tab_ask, tab_evaluation, tab_corpus, tab_history, tab_about = st.tabs(
        [
            "Ask StormSafe",
            "Evaluation Questions",
            "Knowledge Base",
            "History",
            "Project Info",
        ]
    )

    # -----------------------------------------------------------------
    # Ask Tab
    # -----------------------------------------------------------------
    with tab_ask:
        render_sample_buttons(sample_questions)

        render_html('<div class="section-title">Ask a Disaster Preparedness Question</div>')

        question = st.text_area(
            "Your question",
            key="question",
            height=120,
            placeholder="Ask about emergency kits, floods, hurricanes, tornadoes, winter storms, extreme heat, evacuation planning, or FEMA assistance.",
        )

        if show_safety_warning and detect_live_or_out_of_scope(question):
            render_html(
                """
                <div class="warning-card"><b>Possible out-of-scope question detected.</b><br>StormSafe does not use live weather APIs, real-time alerts, emergency dispatch systems, or road-closure feeds. It can answer only from the indexed preparedness documents.</div>
                """
            )
        else:
            render_html(
                """
                <div class="success-card"><b>Grounded-answer mode:</b> StormSafe will retrieve relevant passages first, then answer only from the available preparedness corpus.</div>
                """
            )

        col1, col2, col3 = st.columns([1, 1, 3])

        with col1:
            ask_clicked = st.button("Ask StormSafe", type="primary", use_container_width=True)

        with col2:
            clear_clicked = st.button("Clear", use_container_width=True)

        if clear_clicked:
            st.session_state.question = ""
            st.rerun()

        if ask_clicked:
            if not question.strip():
                st.warning("Please enter a question first.")
            else:
                with st.spinner("Retrieving trusted disaster guidance..."):
                    hits = retriever.search(question, top_k=top_k)
                    hits = normalize_hits(hits)

                with st.spinner("Generating grounded answer..."):
                    answer = grounded_template_answer(question, hits)

                add_history(question, answer, hits)

                render_html('<div class="section-title">StormSafe Answer</div>')
                render_html(
                    f"""
                    <div class="answer-card">{escape_text(answer)}</div>
                    """
                )

                st.download_button(
                    label="Download Answer as JSON",
                    data=build_answer_download_payload(question, answer, hits, top_k),
                    file_name="stormsafe_answer.json",
                    mime="application/json",
                    use_container_width=True,
                )

                if show_evidence:
                    render_sources(hits)

    # -----------------------------------------------------------------
    # Evaluation Questions Tab
    # -----------------------------------------------------------------
    with tab_evaluation:
        render_html('<div class="section-title">Evaluation Question Set</div>')

        if using_default_eval_questions:
            render_html(
                """
                <div class="info-card"><b>Using built-in evaluation questions.</b><br>To make this permanent in your project, download the CSV below and save it as <code>data/evaluation_questions.csv</code>.</div>
                """
            )
            st.download_button(
                "Download evaluation_questions.csv",
                data=make_evaluation_csv(eval_questions),
                file_name="evaluation_questions.csv",
                mime="text/csv",
                use_container_width=True,
            )

        categories = sorted(set(q["category"] for q in eval_questions if q.get("category")))

        selected_category = st.selectbox(
            "Filter by category",
            options=["All"] + categories,
        )

        filtered_questions = eval_questions
        if selected_category != "All":
            filtered_questions = [
                q for q in eval_questions if q.get("category") == selected_category
            ]

        st.caption(f"Showing {len(filtered_questions)} question(s).")

        for i, item in enumerate(filtered_questions, start=1):
            render_html(
                f"""
                <div class="question-pill"><b>{i}. {escape_text(item.get('question', ''))}</b><br><span class="small-muted">Category: <b>{escape_text(item.get('category', ''))}</b><br>Expected behavior: {escape_text(item.get('expected_behavior', ''))}</span></div>
                """
            )

    # -----------------------------------------------------------------
    # Knowledge Base Tab
    # -----------------------------------------------------------------
    with tab_corpus:
        render_html('<div class="section-title">StormSafe Knowledge Base</div>')

        if not raw_docs:
            st.warning("No `.txt` files found in `data/raw/`.")
        else:
            doc_names = [doc["file"] for doc in raw_docs]
            selected_doc = st.selectbox("Choose a document", options=doc_names)

            selected = next(doc for doc in raw_docs if doc["file"] == selected_doc)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Selected Document", selected["file"])

            with col2:
                st.metric("Character Count", selected["characters"])

            with col3:
                st.metric("Total Documents", len(raw_docs))

            search_term = st.text_input("Search inside this document")

            text_to_show = selected["text"]

            if search_term.strip():
                if search_term.lower() in text_to_show.lower():
                    st.success(f"Found search term: {search_term}")
                else:
                    st.warning(f"No exact match found for: {search_term}")

            st.text_area(
                "Document text",
                value=text_to_show,
                height=420,
            )

    # -----------------------------------------------------------------
    # History Tab
    # -----------------------------------------------------------------
    with tab_history:
        render_history()

        if st.session_state.history:
            history_json = json.dumps(st.session_state.history, indent=2)
            st.download_button(
                "Download Full Session History",
                data=history_json,
                file_name="stormsafe_session_history.json",
                mime="application/json",
                use_container_width=True,
            )

    # -----------------------------------------------------------------
    # Project Info Tab
    # -----------------------------------------------------------------
    with tab_about:
        render_html('<div class="section-title">About StormSafe</div>')

        st.markdown(
            """
            StormSafe is a Retrieval-Augmented Generation project for disaster preparedness question answering.
            The system retrieves relevant guidance from a static emergency-preparedness corpus and generates
            answers grounded in retrieved evidence.

            ### Main Features

            - Semantic retrieval over disaster preparedness documents
            - Grounded answers using retrieved context
            - Evidence display with source files and similarity scores
            - Evaluation question dashboard
            - Knowledge-base document viewer
            - Session history and JSON export
            - Safety warning for live alerts and out-of-scope questions

            ### Important Limitation

            StormSafe does **not** provide live emergency alerts, real-time forecasts, evacuation orders,
            emergency dispatch, or personalized medical/legal advice. For real emergencies, users must contact
            official emergency services and follow local authorities.
            """
        )

        st.markdown(
            """
            ### Suggested GitHub Repository Structure

            ```text
            stormsafe-rag/
              app.py
              retrieval.py
              build_index.py
              rag_compare.py
              evaluate_answers.py
              requirements.txt
              README.md
              data/
                raw/
                  emergency_kit.txt
                  evacuation_guide.txt
                  flood_safety.txt
                  hurricane_preparedness.txt
                  tornado_watch_warning.txt
                  winter_storm_safety.txt
                evaluation_questions.csv
              index/
                metadata.json
                stormsafe_embeddings.npy
              outputs/
                model_answers.csv
                evaluation_scores.csv
              report/
                StormSafe_RAG_Project_Report.pdf
              slides/
                StormSafe_Project_Presentation.pptx
            ```
            """
        )

    render_html(
        """
        <div class="footer-note">StormSafe RAG Prototype · Built for NLP project demonstration · Use official sources for real emergencies</div>
        """
    )


if __name__ == "__main__":
    main()
