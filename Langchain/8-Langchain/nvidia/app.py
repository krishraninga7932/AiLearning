import json
import os
import tempfile
from typing import List

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_astradb import AstraDBVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLEAI_API_KEY", "").strip()
ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT", "").strip()
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "").strip()
ASTRA_DB_COLLECTION_NAME = os.getenv(
    "ASTRA_DB_COLLECTION_NAME", "resume_matcher_vectors"
)
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

st.set_page_config(
    page_title="MatchLens AI — Resume & Job Description Analyzer",
    page_icon="◈",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Unique Theme: Obsidian & Muted Crimson
# Unique Dark Theme: Deep Charcoal & Burnt Rust
st.markdown(
    """
    <style>
        /* Hide default Streamlit sidebar & header bar */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        header[data-testid="stHeader"] {
            display: none !important;
        }

        .stApp {
            background-color: #0D0D0F;
            color: #F4F4F5;
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }

        .block-container {
            padding-top: 2.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 900px !important;
        }

        /* Header */
        .brand-pill {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #E06D53;
            background-color: rgba(200, 75, 49, 0.12);
            border: 1px solid rgba(200, 75, 49, 0.35);
            padding: 0.26rem 0.72rem;
            border-radius: 6px;
            margin-bottom: 0.65rem;
        }
        .app-title {
            font-size: 2.2rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            line-height: 1.12;
            margin: 0;
            color: #F4F4F5;
        }
        .app-title span {
            color: #C84B31;
        }
        .app-subtitle {
            font-size: 0.95rem;
            color: #9A9AA2;
            margin-top: 0.45rem;
            margin-bottom: 1.1rem;
        }

        /* Panel labels */
        .panel-label {
            font-size: 0.74rem;
            font-weight: 700;
            color: #E06D53;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 0.55rem;
        }

        /* File uploader */
        [data-testid="stFileUploader"] {
            background-color: #16161A;
            border: 1.5px dashed #32323A;
            border-radius: 10px;
            padding: 1.05rem;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }
        [data-testid="stFileUploader"]:hover {
            border-color: #C84B31;
            background-color: #1B191C;
        }
        [data-testid="stFileUploader"] section {
            background-color: transparent !important;
        }
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] p {
            color: #D4D4D8 !important;
        }
        [data-testid="stFileUploader"] button {
            background-color: #232329 !important;
            color: #F4F4F5 !important;
            border: 1px solid #3A3A44 !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
        }
        [data-testid="stFileUploader"] button:hover {
            border-color: #C84B31 !important;
            color: #E06D53 !important;
        }

        /* Text area */
        .stTextArea textarea {
            background-color: #16161A !important;
            color: #F4F4F5 !important;
            border: 1px solid #27272E !important;
            border-radius: 10px !important;
            padding: 0.95rem 1.05rem !important;
            font-size: 0.94rem !important;
            line-height: 1.55 !important;
        }
        .stTextArea textarea::placeholder {
            color: #64646E !important;
        }
        .stTextArea textarea:focus {
            border-color: #C84B31 !important;
            box-shadow: 0 0 0 1px #C84B31 !important;
        }

        /* Primary button (Burnt Rust) */
        .stButton > button[kind="primary"] {
            background-color: #C84B31 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.65rem 1.9rem !important;
            font-size: 0.94rem !important;
            letter-spacing: 0.01em;
            transition: background-color 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #DC5A3F !important;
        }

        /* Secondary & download buttons */
        .stButton > button[kind="secondary"],
        .stDownloadButton > button {
            background-color: #16161A !important;
            color: #D4D4D8 !important;
            border: 1px solid #32323A !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
        }
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {
            border-color: #C84B31 !important;
            color: #E06D53 !important;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background-color: #16161A;
            border: 1px solid #27272E;
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
        }
        [data-testid="stMetricLabel"] p {
            color: #9A9AA2 !important;
            font-size: 0.74rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        [data-testid="stMetricValue"] {
            color: #F4F4F5 !important;
            font-weight: 800 !important;
        }

        /* Progress bar */
        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, #9E3622 0%, #E06D53 100%) !important;
        }
        .stProgress > div > div {
            background-color: #232329 !important;
        }

        /* Verdict card */
        .verdict-box {
            background-color: #16161A;
            border-left: 3.5px solid #C84B31;
            border-top: 1px solid #27272E;
            border-right: 1px solid #27272E;
            border-bottom: 1px solid #27272E;
            border-radius: 8px;
            padding: 1.2rem 1.4rem;
            margin: 1rem 0 1.35rem 0;
        }
        .verdict-title {
            font-size: 1.06rem;
            font-weight: 700;
            color: #E06D53;
            margin-bottom: 0.35rem;
        }
        .verdict-text {
            font-size: 0.94rem;
            color: #D4D4D8;
            line-height: 1.6;
            margin: 0;
        }

        /* Rewrite cards */
        .rewrite-card {
            background-color: #16161A;
            border: 1px solid #27272E;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
        }
        .rewrite-focus {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #E06D53;
            margin-bottom: 0.35rem;
        }
        .rewrite-text {
            font-size: 0.93rem;
            color: #E4E4E7;
            line-height: 1.55;
            margin: 0;
        }

        /* Status widget */
        [data-testid="stStatusWidget"] {
            background-color: #16161A !important;
            border: 1px solid #27272E !important;
            border-radius: 10px !important;
        }

        /* Dividers & typography */
        hr {
            border-color: #27272E !important;
            margin: 1.6rem 0 !important;
        }
        h2, h3, h4 {
            color: #F4F4F5 !important;
            letter-spacing: -0.02em;
        }
        p, li {
            color: #D4D4D8;
        }
        .stCaption, [data-testid="stCaptionContainer"] p {
            color: #9A9AA2 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)



@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Load the local embedding model once without showing an internal spinner."""
    return HuggingFaceEmbeddings(model_name=DEFAULT_EMBED_MODEL)


class BulletRewrite(BaseModel):
    original_focus: str = Field(description="Brief topic or skill being strengthened")
    rewritten_bullet: str = Field(
        description="ATS-friendly resume bullet point tailored to the job description with strong action verbs"
    )


class ResumeMatchAnalysis(BaseModel):
    ats_match_score: int = Field(
        ge=0, le=100, description="Overall match percentage from 0 to 100"
    )
    worth_applying_verdict: str = Field(
        description="Clear verdict: e.g., 'Strong Match – Apply Now', 'Moderate Match – Tailor First', or 'Low Match – Major Gaps'"
    )
    summary_verdict: str = Field(
        description="2-3 sentence candid summary of how well the candidate fits this role"
    )
    matched_skills: List[str] = Field(
        description="Skills, tools, and requirements from the job description present in the resume"
    )
    missing_skills: List[str] = Field(
        description="Important skills or keywords from the job description missing or weak in the resume"
    )
    tailored_bullet_rewrites: List[BulletRewrite] = Field(
        description="3 rewritten resume bullet points tailored to the job description"
    )
    interview_prep_tips: List[str] = Field(
        description="3 specific technical or project talking points to prepare"
    )


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Calculates cosine similarity between two embedding vectors."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def load_and_index_resume(uploaded_file, embeddings):
    """
    Saves the uploaded PDF to a temporary file, extracts text, splits it into
    sections, tags each section with the filename, and indexes it in Astra DB.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    full_text = "\n\n".join(doc.page_content for doc in docs)

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.metadata["source_file"] = uploaded_file.name

    vectorstore = AstraDBVectorStore(
        embedding=embeddings,
        collection_name=ASTRA_DB_COLLECTION_NAME,
        api_endpoint=ASTRA_DB_API_ENDPOINT,
        token=ASTRA_DB_APPLICATION_TOKEN,
    )
    vectorstore.add_documents(chunks)
    return full_text, len(docs), chunks, vectorstore


# Session State
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Header Row
hcol1, hcol2 = st.columns([4, 1])
with hcol1:
    st.markdown(
        """
        <div class="brand-pill">AI Resume Analyzer</div>
        <div class="app-title">MatchLens <span>AI</span></div>
        <div class="app-subtitle">Compare your resume against any job description, uncover skill gaps, and get tailored bullet points.</div>
        """,
        unsafe_allow_html=True,
    )
with hcol2:
    st.write("")
    st.write("")
    if st.button("Clear Report", use_container_width=True):
        st.session_state.last_result = None
        st.rerun()

st.divider()

# Input Workspace (Two-Column Layout)
left_col, right_col = st.columns([1, 1.35], gap="large")

with left_col:
    st.markdown('<div class="panel-label">01 · Resume PDF</div>', unsafe_allow_html=True)
    uploaded_resume = st.file_uploader(
        "Upload your resume in PDF format",
        type=["pdf"],
        label_visibility="collapsed",
    )

with right_col:
    st.markdown('<div class="panel-label">02 · Job Description</div>', unsafe_allow_html=True)
    job_description = st.text_area(
        "Paste the complete job description",
        height=185,
        label_visibility="collapsed",
        placeholder="Paste the full role title, responsibilities, and required skills here...",
    )

# Action Row
btn_col, _ = st.columns([1, 2.2])
with btn_col:
    analyze_clicked = st.button("Analyze Match", type="primary", use_container_width=True)

# Analysis Pipeline
if analyze_clicked:
    jd_text = (job_description or "").strip()

    if not GOOGLE_API_KEY:
        st.error("API configuration is missing. Please add `GOOGLEAI_API_KEY` to your `.env` file.")
        st.stop()
    if not ASTRA_DB_API_ENDPOINT or not ASTRA_DB_APPLICATION_TOKEN:
        st.error("Database configuration is missing. Please verify your Astra DB credentials in `.env`.")
        st.stop()
    if uploaded_resume is None:
        st.warning("Please upload your resume PDF before running the analysis.")
        st.stop()
    if not jd_text:
        st.warning("Please paste a job description before running the analysis.")
        st.stop()

    with st.status("Analyzing your resume and job description...", expanded=True) as status:
        try:
            st.write("Reading and validating your resume PDF...")
            embeddings = get_embeddings()

            st.write("Preparing document sections for analysis...")
            full_resume_text, page_count, chunks, vectorstore = load_and_index_resume(
                uploaded_resume, embeddings
            )

            st.write("Comparing your resume against the job description...")
            resume_vec = embeddings.embed_query(full_resume_text[:4000])
            jd_vec = embeddings.embed_query(jd_text[:4000])
            semantic_score = round(
                max(0.0, cosine_similarity(resume_vec, jd_vec)) * 100, 1
            )

            retriever = vectorstore.as_retriever(
                search_kwargs={
                    "k": 6,
                    "filter": {"source_file": uploaded_resume.name},
                }
            )
            relevant_docs = retriever.invoke(jd_text)
            retrieved_context = "\n\n---\n\n".join(
                f"[Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
                for doc in relevant_docs
            )

            st.write("Generating your personalized match report...")
            llm = ChatGoogleGenerativeAI(
                model=DEFAULT_MODEL,
                google_api_key=GOOGLE_API_KEY,
                temperature=0.2,
            )
            structured_llm = llm.with_structured_output(ResumeMatchAnalysis)

            prompt = ChatPromptTemplate.from_template(
                """You are a senior technical recruiter and ATS optimization expert.
Evaluate whether this candidate's resume is a strong match for the job description.
Base your analysis strictly on the provided resume context—do NOT invent skills or experience.

<job_description>
{job_description}
</job_description>

<retrieved_resume_sections>
{resume_context}
</retrieved_resume_sections>

Return an honest ATS match score, a clear worth-applying verdict, matched and missing skills,
3 rewritten bullet points tailored to the job description, and 3 interview preparation talking points."""
            )

            result: ResumeMatchAnalysis = (prompt | structured_llm).invoke(
                {
                    "job_description": jd_text,
                    "resume_context": retrieved_context,
                }
            )

            st.session_state.last_result = {
                "resume_name": uploaded_resume.name,
                "page_count": page_count,
                "semantic_score": semantic_score,
                "chunk_count": len(chunks),
                "analysis": result.model_dump(),
            }

            status.update(label="Analysis complete", state="complete", expanded=False)

        except Exception:
            status.update(label="Unable to complete analysis", state="error", expanded=True)
            st.error(
                "Something went wrong while analyzing your resume. Please confirm your PDF is text-readable and your API credentials are valid, then try again."
            )
            st.stop()

# Results Dashboard
if st.session_state.last_result:
    data = st.session_state.last_result
    analysis = data["analysis"]

    st.divider()
    st.subheader("Match Analysis Report")
    st.caption(f"Resume: {data['resume_name']}  •  Pages read: {data['page_count']}")

    m1, m2, m3 = st.columns(3)
    m1.metric("ATS Match Score", f"{analysis['ats_match_score']}%")
    m2.metric("Semantic Similarity", f"{data['semantic_score']}%")
    m3.metric("Sections Analyzed", data["chunk_count"])

    st.progress(min(max(analysis["ats_match_score"], 0), 100) / 100)

    st.markdown(
        f"""
        <div class="verdict-box">
            <div class="verdict-title">{analysis['worth_applying_verdict']}</div>
            <p class="verdict-text">{analysis['summary_verdict']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Matched Skills")
        for skill in analysis["matched_skills"]:
            st.markdown(f"- {skill}")
    with c2:
        st.markdown("#### Missing or Weak Skills")
        for skill in analysis["missing_skills"]:
            st.markdown(f"- {skill}")

    st.markdown("#### Tailored Resume Bullet Rewrites")
    for item in analysis["tailored_bullet_rewrites"]:
        st.markdown(
            f"""
            <div class="rewrite-card">
                <div class="rewrite-focus">{item['original_focus']}</div>
                <p class="rewrite-text">{item['rewritten_bullet']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Interview Preparation Talking Points")
    for tip in analysis["interview_prep_tips"]:
        st.markdown(f"- {tip}")

    st.write("")
    st.download_button(
        label="Download Report (JSON)",
        data=json.dumps(data, indent=2),
        file_name="matchlens_report.json",
        mime="application/json",
    )
