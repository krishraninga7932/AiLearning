import os
import time
from datetime import datetime
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import streamlit as st
from dotenv import load_dotenv
from ddgs import DDGS

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain.agents import create_agent

# Load API key securely from .env
load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="Nexus Search AI",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --- Clean Minimal Chatbot CSS ---
st.markdown(
    """
    <style>
        #MainMenu, footer {visibility: hidden;}
        header[data-testid="stHeader"] {background: transparent;}

        /* Clean sidebar toggle icons */
        [data-testid="stSidebarCollapseButton"] button span,
        [data-testid="stSidebarCollapsedControl"] button span,
        [data-testid="collapsedControl"] button span {
            display: none !important;
        }
        [data-testid="stSidebarCollapseButton"] button::after {
            content: "✕";
            font-size: 1rem;
            color: #d1d5db;
        }
        [data-testid="stSidebarCollapsedControl"] button::after,
        [data-testid="collapsedControl"] button::after {
            content: "☰";
            font-size: 1.15rem;
            color: #d1d5db;
        }

        /* Centered chat width */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 6rem;
            max-width: 780px;
        }

        /* Clean header */
        .hero-title {
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f9fafb;
            margin-bottom: 0.15rem;
        }
        .hero-subtitle {
            font-size: 0.92rem;
            color: #9ca3af;
            margin-bottom: 1.5rem;
        }

        /* Sidebar source pills */
        .source-badge {
            display: inline-block;
            padding: 4px 10px;
            margin: 3px 4px 3px 0;
            border-radius: 999px;
            font-size: 0.78rem;
            color: #e5e7eb;
            background-color: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }

        /* Subtle Edit button under user message */
        div[data-testid="stChatMessage"] button {
            padding: 0.1rem 0.5rem;
            font-size: 0.75rem;
            border-radius: 6px;
            min-height: 1.6rem;
            margin-top: 0.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "editing_index" not in st.session_state:
    st.session_state.editing_index = None

api_key = os.getenv("GROQ_API_KEY", "").strip()

MODEL_OPTIONS = {
    "Balanced (GPT-OSS 120B)": "openai/gpt-oss-120b",
    "Fast (GPT-OSS 20B)": "openai/gpt-oss-20b",
    "Reasoning (Qwen 3.8 27B)": "qwen/qwen3.8-27b",
}

# --- Sidebar ---
with st.sidebar:
    st.markdown("### ✦ Nexus Search AI")
    st.caption("Real-time AI research assistant")
    st.divider()

    if st.button("＋ New Chat", use_container_width=True, disabled=st.session_state.is_generating):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.editing_index = None
        st.session_state.is_generating = False
        st.rerun()

    st.markdown("")
    model_label = st.selectbox(
        "Model",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
        disabled=st.session_state.is_generating
    )
    selected_model = MODEL_OPTIONS[model_label]

    st.markdown("")
    st.markdown("**Connected Sources**")
    st.markdown(
        '<span class="source-badge">🌐 Web Search</span>'
        '<span class="source-badge">📄 arXiv</span>'
        '<span class="source-badge">📚 Wikipedia</span>',
        unsafe_allow_html=True
    )

    st.divider()
    st.caption("Built with LangChain, LangGraph & Groq")


# --- Tools ---
@tool
def arxiv_search(query: str) -> str:
    """Search arXiv for research papers by title, keyword, or paper ID (e.g., 1706.03762)."""
    try:
        query = query.strip()
        if query.replace(".", "").isdigit():
            url = f"https://export.arxiv.org/api/query?id_list={query}&max_results=1"
        else:
            url = f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote(query)}&max_results=1"

        with urllib.request.urlopen(url, timeout=10) as response:
            xml_data = response.read()

        root = ET.fromstring(xml_data)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entry = root.find("atom:entry", ns)
        if entry is None:
            return "No papers found on arXiv."

        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        title = title_el.text.strip() if title_el is not None and title_el.text else "No title"
        summary = summary_el.text.strip() if summary_el is not None and summary_el.text else "No summary"
        return f"Title: {title}\nSummary: {summary[:600]}"
    except Exception as e:
        return f"Arxiv search failed: {e}"


wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper, name="wikipedia")


@tool("Search")
def search(query: str) -> str:
    """Search the web using DuckDuckGo for current events and general web information."""
    try:
        with DDGS(timeout=10) as ddgs:
            results = list(ddgs.text(query, backend="duckduckgo", max_results=3))
        if not results:
            return "No results found on DuckDuckGo."
        return "\n\n".join(
            f"Title: {r.get('title', '')}\nSnippet: {r.get('body', '')}"
            for r in results
        )
    except Exception as e:
        return f"Search failed: {e}"


tools = [search, arxiv_search, wiki]


# --- Typewriter Streaming Helper ---
def stream_text(text: str, placeholder):
    displayed = ""
    words = text.split(" ")
    for i, word in enumerate(words):
        displayed += word + (" " if i < len(words) - 1 else "")
        placeholder.markdown(displayed + "▌")
        time.sleep(0.02)
    placeholder.markdown(text)
    return text


# --- Header ---
st.markdown('<div class="hero-title">✦ Nexus Search AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Ask anything across the live web, research papers, and encyclopedias.</div>',
    unsafe_allow_html=True
)
st.divider()

# --- Starter Prompts (only when chat is empty) ---
if not st.session_state.messages and not st.session_state.is_generating:
    st.caption("TRY ASKING")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📄 Paper 1706.03762", use_container_width=True):
            st.session_state.pending_prompt = "Summarize the arXiv research paper 1706.03762 in simple terms."
            st.session_state.is_generating = True
            st.rerun()
    with col2:
        if st.button("🌐 Latest AI News", use_container_width=True):
            st.session_state.pending_prompt = "What are the biggest AI updates right now?"
            st.session_state.is_generating = True
            st.rerun()
    with col3:
        if st.button("📚 Explain ML", use_container_width=True):
            st.session_state.pending_prompt = "What is Machine Learning according to Wikipedia?"
            st.session_state.is_generating = True
            st.rerun()

# --- Render Chat History ---
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user" and st.session_state.editing_index == idx:
            edited_text = st.text_area(
                "Edit message",
                value=msg["content"],
                key=f"edit_box_{idx}",
                label_visibility="collapsed"
            )
            ec1, ec2, _ = st.columns([1.2, 1, 3])
            with ec1:
                if st.button("Save & Send", key=f"save_edit_{idx}", type="primary", use_container_width=True):
                    if edited_text.strip():
                        st.session_state.messages = st.session_state.messages[:idx]
                        st.session_state.editing_index = None
                        st.session_state.pending_prompt = edited_text.strip()
                        st.session_state.is_generating = True
                        st.rerun()
            with ec2:
                if st.button("Cancel", key=f"cancel_edit_{idx}", use_container_width=True):
                    st.session_state.editing_index = None
                    st.rerun()
        else:
            st.markdown(msg["content"])
            if msg["role"] == "user" and not st.session_state.is_generating:
                if st.button("✎ Edit", key=f"edit_btn_{idx}"):
                    st.session_state.editing_index = idx
                    st.rerun()

# --- Native Fixed Bottom Chat Input (ALWAYS pinned at bottom) ---
prompt_input = st.chat_input(
    placeholder="Generating response... please wait" if st.session_state.is_generating else "Ask anything...",
    disabled=st.session_state.is_generating,
)

if prompt_input and not st.session_state.is_generating:
    st.session_state.pending_prompt = prompt_input.strip()
    st.session_state.is_generating = True
    st.session_state.editing_index = None
    st.rerun()

# --- Generate AI Response ---
if st.session_state.is_generating and st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not api_key:
        error_msg = "Server configuration (`GROQ_API_KEY`) is missing in `.env`."
        with st.chat_message("assistant"):
            st.error(error_msg)
        st.session_state.messages.append({"role": "assistant", "content": error_msg})
        st.session_state.is_generating = False
        st.rerun()

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=selected_model,
        temperature=0,
        streaming=False,
        reasoning_format="parsed"
    )

    today = datetime.now().strftime("%A, %B %d, %Y")

    search_agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            f"You are Nexus Search AI, a helpful and concise research assistant. Today's date is {today}. "
            "Use 'Search' (DuckDuckGo) for web/current info, "
            "'arxiv_search' for research papers, and 'wikipedia' for general topics. "
            "Always use these exact tool names, never put quotation marks inside tool query arguments, "
            "and always provide a clear, well-structured final answer after at most 2 tool calls."
        )
    )

    with st.chat_message("assistant"):
        final_answer = ""
        history = [
            (m["role"], m["content"])
            for m in st.session_state.messages
            if m["content"]
        ]

        with st.status("Thinking...", expanded=True) as status:
            for attempt in range(2):
                try:
                    for chunk in search_agent.stream(
                        {"messages": history},
                        config={"recursion_limit": 8},
                        stream_mode="values"
                    ):
                        latest_msg = chunk["messages"][-1]

                        if hasattr(latest_msg, "tool_calls") and latest_msg.tool_calls:
                            for tc in latest_msg.tool_calls:
                                st.write(f"Searching with **{tc.get('name', 'tool')}**...")
                        elif latest_msg.type == "ai" and latest_msg.content:
                            if isinstance(latest_msg.content, list):
                                final_answer = "".join(
                                    part.get("text", "") if isinstance(part, dict) else str(part)
                                    for part in latest_msg.content
                                )
                            else:
                                final_answer = str(latest_msg.content)
                    status.update(label="Done", state="complete", expanded=False)
                    break
                except Exception:
                    if attempt == 0:
                        st.write("Refining search query...")
                        continue
                    final_answer = "Sorry, I ran into a temporary issue while searching. Please try again."
                    status.update(label="Issue occurred", state="error", expanded=False)
                    break

        if not final_answer:
            final_answer = "Sorry, I couldn't generate an answer. Please try rephrasing your question."

        answer_placeholder = st.empty()
        stream_text(final_answer, answer_placeholder)
        st.session_state.messages.append({"role": "assistant", "content": final_answer})

    st.session_state.is_generating = False
    st.rerun()
