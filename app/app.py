import streamlit as st
import psycopg2
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
import logging
import json
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def connect_to_db():
    
    try:
        conn = psycopg2.connect(
            host=st.secrets["postgres"]["localhost"],
            database=st.secrets["postgres"]["postgres"],
            user=st.secrets["postgres"]["postgres"],
            password=st.secrets["postgres"]["user"],
            port=st.secrets["postgres"]["5432"]
        )
        return conn
    except Exception as e:
        logging.error(f"Database connection failed: {e}")
        st.error(f"Failed to connect to the database: {e}")
        return None

@st.cache_resource
def load_model():
    logging.info("Loading SentenceTransformer model...")
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def generate_embedding(question: str) -> np.ndarray:
    model = load_model()
    return model.encode(question, normalize_embeddings=False).astype(np.float32)

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    denom = (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    if denom == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / denom)

def _vecteur_to_numpy(vecteur_str: str) -> np.ndarray:
    s = vecteur_str.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    return np.fromstring(s, sep=",", dtype=np.float32)

def semantic_search(question: str, top_k: int = 3, use_mock: bool = False) -> list:
    if not question or not question.strip():
        return []

    curr_q_vec = generate_embedding(question)

    scored = []

    if use_mock:
        try:
            mock_path = os.path.join(os.path.dirname(__file__), "embeddings.json")
            with open(mock_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for row in data:
                texte_fragment = row.get("texte_fragment")
                vecteur_str = row.get("vecteur")
                if not vecteur_str:
                    continue
                v_vec = _vecteur_to_numpy(vecteur_str)
                if v_vec.shape[0] != curr_q_vec.shape[0]:
                    continue
                score = cosine_similarity(curr_q_vec, v_vec)
                scored.append((texte_fragment, score))
        except Exception as e:
            logging.error(f"Error reading mock database: {e}")
            raise e
    else:
        conn = connect_to_db()
        if not conn:
            raise RuntimeError("Could not connect to database for semantic search.")

        try:
            sql = "SELECT id, texte_fragment, vecteur FROM embeddings"
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
                
                for _id, texte_fragment, vecteur in rows:
                    if not vecteur:
                        continue
                        
                    v_vec = _vecteur_to_numpy(vecteur)
                    
                    if v_vec.shape[0] != curr_q_vec.shape[0]:
                        continue
                    
                    score = cosine_similarity(curr_q_vec, v_vec)
                    scored.append((texte_fragment, score))
        except Exception as e:
            logging.error(f"Error fetching from database: {e}")
            raise e
        finally:
            conn.close()

    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:top_k]



def main():
    st.set_page_config(page_title="Bakery Search", page_icon="🍞", layout="centered")

    # ── Custom CSS ──────────────────────────────────────────────────────────────
    st.markdown("""
    <style>
        /* Page background */
        .stApp { background-color: #fdf8f3; }

        /* Hide default Streamlit header decoration */
        .block-container { padding-top: 2rem; max-width: 780px; }

        /* Hero banner */
        .hero {
            background: linear-gradient(135deg, #c8702a 0%, #e8a95e 100%);
            border-radius: 16px;
            padding: 2rem 2.5rem;
            margin-bottom: 1.5rem;
            color: white;
        }
        .hero h1 { font-size: 2rem; margin: 0 0 .4rem 0; }
        .hero p  { font-size: 1rem; opacity: .88; margin: 0; }

        /* Search box */
        .stTextInput > div > div > input {
            border-radius: 12px;
            border: 2px solid #e0c9b0;
            padding: 0.6rem 1rem;
            background: #fff;
            font-size: 1rem;
        }
        .stTextInput > div > div > input:focus {
            border-color: #c8702a;
            box-shadow: 0 0 0 3px rgba(200,112,42,.15);
        }

        /* Select box */
        .stSelectbox > div > div {
            border-radius: 12px;
            border: 2px solid #e0c9b0 !important;
            background: #fff;
        }

        /* Search button */
        .stButton > button {
            background: linear-gradient(135deg, #c8702a, #e8a95e);
            color: white;
            border: none;
            border-radius: 12px;
            padding: .6rem 2.2rem;
            font-size: 1rem;
            font-weight: 600;
            width: 100%;
            transition: opacity .2s;
        }
        .stButton > button:hover { opacity: .88; }

        /* Result cards */
        .result-card {
            background: #ffffff;
            border: 1.5px solid #ecdcc8;
            border-left: 5px solid #c8702a;
            border-radius: 14px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,.06);
        }
        .result-rank {
            font-size: .75rem;
            font-weight: 700;
            letter-spacing: .08em;
            color: #c8702a;
            text-transform: uppercase;
            margin-bottom: .35rem;
        }
        .result-text { font-size: .97rem; color: #333; line-height: 1.6; }
        .result-score {
            display: inline-block;
            margin-top: .8rem;
            background: #fdf0e6;
            color: #c8702a;
            font-weight: 600;
            font-size: .85rem;
            padding: .25rem .8rem;
            border-radius: 20px;
        }

        /* Info expander */
        .streamlit-expanderHeader {
            background: #fff7ef;
            border-radius: 10px;
            font-weight: 600;
            color: #7a4010;
        }

        /* Sidebar toggle */
        section[data-testid="stSidebar"] { background: #fff7ef; }
    </style>
    """, unsafe_allow_html=True)

    # ── Hero Banner ─────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <h1>🍞 Bakery Formulation Search</h1>
        <p>Ask about ingredients, enzymes, additives — powered by semantic AI search.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── How it works ────────────────────────────────────────────────────────────
    with st.expander("ℹ️ How does semantic search work?"):
        st.markdown("""
        **Semantic Search** finds results based on *meaning*, not exact keywords:
        - 🔢 **Embedding** — your question is mapped to a vector using `all-MiniLM-L6-v2`
        - 🗄️ **Retrieval** — the app queries a PostgreSQL database of text fragments
        - 📐 **Matching** — cosine similarity ranks the closest document vectors
        """)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Sidebar ──────────────────────────────────────────────────────────────────
    use_mock = st.sidebar.checkbox(
        "🗂 Use Mock Database (JSON)",
        value=True,
        help="Toggle between PostgreSQL and local JSON data"
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model:** `all-MiniLM-L6-v2`")
    st.sidebar.markdown("**Top-K results:** 3")

    # ── Search Form ──────────────────────────────────────────────────────────────
    example_questions = [
        "Select an example…",
        "Recommended dosage of alpha-amylase and xylanase?",
        "What are the benefits of ascorbic acid in bread?",
        "Typical usage of enzymes in pastry",
    ]

    col1, col2 = st.columns([2, 1])
    with col1:
        custom_question = st.text_input(
            "Your question",
            placeholder="e.g., Recommended dosage of alpha-amylase?",
            label_visibility="collapsed",
        )
    with col2:
        selected_example = st.selectbox(
            "Examples",
            example_questions,
            label_visibility="collapsed",
        )

    question = (
        custom_question
        if custom_question
        else (selected_example if selected_example != "Select an example…" else None)
    )

    search_clicked = st.button("🔍 Search", use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Results ──────────────────────────────────────────────────────────────────
    if search_clicked:
        if not question:
            st.warning("⚠️ Please enter or select a question first.")
        else:
            db_label = "JSON mock database" if use_mock else "PostgreSQL"
            with st.spinner(f"Searching {db_label}…"):
                try:
                    results = semantic_search(question, top_k=3, use_mock=use_mock)

                    if not results:
                        st.warning("No results found — try a different query.")
                    else:
                        st.success(f"✅ Top {len(results)} results for: *{question}*")
                        for i, (text, score) in enumerate(results, 1):
                            st.markdown(f"""
                            <div class="result-card">
                                <div class="result-rank">Result {i}</div>
                                <div class="result-text">{text}</div>
                                <span class="result-score">Similarity: {score:.2%}</span>
                            </div>
                            """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"❌ Search error: {e}")


if __name__ == "__main__":
    main()
