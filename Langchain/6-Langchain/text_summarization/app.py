import os
import validators
import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_community.document_loaders import YoutubeLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ---------------------------------------------------------
# 1. Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="BriefAI • YouTube & Web Summarizer",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------
# 2. Midnight-Indigo SaaS Theme (Matches Header & Footer)
# ---------------------------------------------------------
st.markdown(
    """
    <style>
        /* Base App Surface */
        .stApp {
            background: radial-gradient(circle at 50% -10%, rgba(99, 102, 241, 0.18), transparent 45%),
                        radial-gradient(circle at 90% 100%, rgba(139, 92, 246, 0.10), transparent 40%),
                        #0B0F19;
            color: #F8FAFC;
        }

        /* Seamless Header & Footer Match */
        header[data-testid="stHeader"] {
            background: #0B0F19 !important;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
        }
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div,
        footer {
            background: #0B0F19 !important;
            color: #64748B !important;
        }

        /* Main Container Spacing */
        .block-container {
            padding-top: 3.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 820px;
        }

        /* Brand Name / Logo */
        .brand-logo {
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #FFFFFF;
            margin-bottom: 1rem;
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
        }
        .brand-logo span {
            background: linear-gradient(135deg, #818CF8 0%, #C084FC 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        /* Hero Section */
        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            background: rgba(99, 102, 241, 0.12);
            color: #A5B4FC;
            border: 1px solid rgba(99, 102, 241, 0.30);
            margin-bottom: 0.9rem;
        }
        .hero-title {
            font-size: 2.4rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.15;
            background: linear-gradient(135deg, #FFFFFF 0%, #C7D2FE 50%, #818CF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        .hero-subtitle {
            color: #94A3B8;
            font-size: 1rem;
            margin-bottom: 2rem;
        }

        /* Input, TextArea & Selectbox Styling */
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea {
            background-color: #111827 !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(148, 163, 184, 0.20) !important;
            border-radius: 12px !important;
            padding: 0.75rem 1rem !important;
            font-size: 0.95rem !important;
        }
        div[data-testid="stTextInput"] input:focus,
        div[data-testid="stTextArea"] textarea:focus {
            border-color: #6366F1 !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
        }
        div[data-testid="stSelectbox"] > div > div {
            background-color: #111827 !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(148, 163, 184, 0.20) !important;
            border-radius: 12px !important;
        }

        /* Primary Gradient Button */
        div.stButton > button {
            background: linear-gradient(135deg, #6366F1 0%, #7C3AED 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 0.65rem 1.4rem !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            transition: all 0.2s ease !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.30);
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45);
            filter: brightness(1.06);
        }

        /* Subtle Footer */
        .custom-footer {
            text-align: center;
            color: #475569;
            font-size: 0.8rem;
            margin-top: 3rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(255, 255, 255, 0.05);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 3. Silent API Key Check (.env + Streamlit Cloud Secrets)
# ---------------------------------------------------------
groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
if not groq_api_key:
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY", "").strip()
    except Exception:
        groq_api_key = ""

# Brand & Hero Header
st.markdown("<div class='brand-logo'>✦ Brief<span>AI</span></div>", unsafe_allow_html=True)
st.markdown("<br><div class='hero-badge'>✦ AI Content Summarizer</div>", unsafe_allow_html=True)
st.markdown("<div class='hero-title'>Turn Long Videos & Articles into Instant Briefs</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-subtitle'>Paste any YouTube video, web article URL, or raw transcript below to extract a clean, structured summary.</div>",
    unsafe_allow_html=True,
)

if not groq_api_key:
    st.error("`GROQ_API_KEY` not found. Please add it to your `.env` file or Streamlit Cloud Secrets.")
    st.stop()

# ---------------------------------------------------------
# 4. Clean Inline Input Controls (No Sidebar)
# ---------------------------------------------------------
input_mode = st.radio(
    "Input Mode",
    options=["URL (Web / YouTube)", "Paste Text / Transcript"],
    horizontal=True,
    label_visibility="collapsed",
)

col_input, col_model = st.columns([2.6, 1.1])

with col_model:
    model_name = st.selectbox(
        "Model",
        options=[
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
        ],
        index=0,
        label_visibility="collapsed",
    )

generic_url = ""
pasted_text = ""

with col_input:
    if input_mode == "URL (Web / YouTube)":
        generic_url = st.text_input(
            "Content URL",
            placeholder="https://example.com/article or https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
    else:
        pasted_text = st.text_area(
            "Paste Text",
            placeholder="Paste any article text or YouTube transcript here...",
            height=150,
            label_visibility="collapsed",
        )

summarize_clicked = st.button("Generate Summary", use_container_width=True)

# ---------------------------------------------------------
# 5. Prompt & Chain Setup
# ---------------------------------------------------------
prompt_temp = """
Provide a clear, well-structured summary of the following content in about 300 words.
Include a short title and key bullet points:

Content:
{text}
"""
prompt = PromptTemplate(template=prompt_temp, input_variables=["text"])

# ---------------------------------------------------------
# 6. Summarize Action
# ---------------------------------------------------------
if summarize_clicked:
    full_text = ""

    if input_mode == "URL (Web / YouTube)":
        if not generic_url.strip():
            st.error("Please enter a YouTube or Website URL.")
            st.stop()
        elif not validators.url(generic_url):
            st.error("Please enter a valid URL (YouTube video or Website).")
            st.stop()
    else:
        if not pasted_text.strip():
            st.error("Please paste some text or a transcript to summarize.")
            st.stop()

    try:
        with st.spinner("Analyzing content and crafting your summary..."):
            llm = ChatGroq(model=model_name, groq_api_key=groq_api_key)
            chain = prompt | llm | StrOutputParser()

            if input_mode == "URL (Web / YouTube)":
                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(
                        generic_url,
                        add_video_info=False,
                        language=["en", "hi"],
                    )
                else:
                    loader = WebBaseLoader(
                        web_paths=[generic_url],
                        header_template={
                            "User-Agent": (
                                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                "AppleWebKit/537.36 (KHTML, like Gecko) "
                                "Chrome/120.0.0.0 Safari/537.36"
                            )
                        },
                    )

                docs = loader.load()

                if not docs or not docs[0].page_content.strip():
                    st.warning("Could not extract any text from this URL.")
                    st.stop()

                full_text = "\n\n".join(doc.page_content for doc in docs)
            else:
                full_text = pasted_text.strip()

            # Short content -> Stuff (1 call)
            # Long content  -> Map-Reduce with 6000-char chunks
            if len(full_text) <= 12000:
                output_summary = chain.invoke({"text": full_text})
            else:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=6000, chunk_overlap=200
                )
                chunks = splitter.split_text(full_text)

                map_prompt = PromptTemplate(
                    template="Summarize this section concisely:\n{text}",
                    input_variables=["text"],
                )
                map_chain = map_prompt | llm | StrOutputParser()
                chunk_summaries = map_chain.batch(
                    [{"text": c} for c in chunks],
                    config={"max_concurrency": 2},
                )
                output_summary = chain.invoke(
                    {"text": "\n\n".join(chunk_summaries)}
                )

        st.markdown(output_summary)

    except Exception as e:
        err_msg = str(e)
        if "blocking requests from your IP" in err_msg or "IpBlocked" in err_msg or "RequestBlocked" in err_msg:
            st.warning(
                "YouTube blocks transcript requests from cloud server IPs (Streamlit Cloud). "
                "You can still test any **web article URL**, or switch to **Paste Text / Transcript** above to summarize a YouTube transcript directly."
            )
        else:
            st.error(f"Error: {e}")

st.markdown(
    "<div class='custom-footer'>BriefAI • Powered by LangChain & Groq</div>",
    unsafe_allow_html=True,
)
