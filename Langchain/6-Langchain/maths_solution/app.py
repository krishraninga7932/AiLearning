import os
import numexpr
import wikipedia
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

st.set_page_config(
    page_title="Math Problem Solver",
    page_icon="∑",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Warm Linen & Deep Espresso Theme (Minimal, Balanced, No Sidebar/Header)
st.markdown(
    """
    <style>
        /* Hide sidebar & top white deploy bar completely */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        header[data-testid="stHeader"] {
            display: none !important;
        }

        /* Warm Linen background */
        .stApp {
            background-color: #F6F4F0;
            color: #2C2621;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }

        /* Clean centered spacing */
        .block-container {
            padding-top: 2.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 760px !important;
        }

        /* Header */
        .header-title {
            font-size: 1.7rem;
            font-weight: 700;
            color: #1F1B18;
            letter-spacing: -0.025em;
            margin: 0;
        }
        .header-sub {
            font-size: 0.92rem;
            color: #6B625A;
            margin-top: 0.2rem;
        }

        /* Chat cards */
        [data-testid="stChatMessage"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E0D8;
            border-radius: 12px;
            padding: 0.95rem 1.2rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 1px 3px rgba(44, 38, 33, 0.04);
        }

        /* Input label & textarea */
        .stTextArea label p {
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            color: #4A423B !important;
            margin-bottom: 0.3rem !important;
        }
        .stTextArea textarea {
            background-color: #FFFFFF !important;
            color: #1F1B18 !important;
            border: 1px solid #D6CFC4 !important;
            border-radius: 10px !important;
            padding: 0.8rem 0.9rem !important;
            font-size: 0.95rem !important;
            line-height: 1.5 !important;
        }
        .stTextArea textarea:focus {
            border-color: #2C2621 !important;
            box-shadow: 0 0 0 1px #2C2621 !important;
        }

        /* Primary button (Deep Espresso) */
        .stButton > button[kind="primary"] {
            background-color: #2C2621 !important;
            color: #FAF9F7 !important;
            border: none !important;
            border-radius: 9px !important;
            font-weight: 500 !important;
            padding: 0.55rem 1.8rem !important;
            transition: background-color 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #473D35 !important;
        }

        /* Secondary buttons (Sample prompts & Clear Chat) */
        .stButton > button[kind="secondary"] {
            background-color: #FFFFFF !important;
            color: #3D352E !important;
            border: 1px solid #DCD6CC !important;
            border-radius: 9px !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            transition: all 0.15s ease;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: #8C7265 !important;
            color: #1F1B18 !important;
            background-color: #FCFBFA !important;
        }

        /* Subtle divider */
        hr {
            border-color: #E5E0D8 !important;
            margin: 1rem 0 1.3rem 0 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Default API key from .env (uppercase GOOGLEAI_API_KEY)
google_api_key = os.getenv("GOOGLEAI_API_KEY", "").strip()

if not google_api_key:
    st.error("GOOGLEAI_API_KEY not found in .env file.")
    st.stop()

# Top Header Row (Title + Clear Chat)
hcol1, hcol2 = st.columns([4, 1])
with hcol1:
    st.markdown(
        """
        <div class="header-title">Math Problem Solver</div>
        <div class="header-sub">Step-by-step calculations and quick factual lookups</div>
        """,
        unsafe_allow_html=True,
    )
with hcol2:
    if st.button("Clear Chat", use_container_width=True):
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Hi! Ask me any math or factual question."}
        ]
        st.session_state["input_question"] = ""
        st.rerun()

st.divider()

# LLM Setup
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=google_api_key,
)

# Reasoning Chain
reasoning_prompt = PromptTemplate(
    input_variables=["question"],
    template="""
    Solve the following mathematical question logically with a clear step-by-step explanation.
    Question: {question}
    Answer:
    """,
)
reasoning_chain = reasoning_prompt | llm | StrOutputParser()

# Tools
@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for factual information about any topic."""
    try:
        return wikipedia.summary(query, sentences=3)
    except Exception as e:
        return f"Wikipedia search failed: {e}"

@tool
def calculator(expression: str) -> str:
    """Evaluate a pure mathematical expression like '5 + 7 - 2 + 12 + 2*25'."""
    try:
        result = numexpr.evaluate(expression).item()
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}. Pass only valid math expressions."

@tool
def reasoning_tool(question: str) -> str:
    """Use this tool for step-by-step logical and math word-problem reasoning."""
    return reasoning_chain.invoke({"question": question})

# Create Agent
assistant_agent = create_agent(
    model=llm,
    tools=[wikipedia_search, calculator, reasoning_tool],
    system_prompt=(
        "You are a helpful Math & Search assistant. "
        "Use the calculator tool for exact arithmetic and explain your steps clearly in clean Markdown."
    ),
)

# Session State
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi! Ask me any math or factual question."}
    ]

if "input_question" not in st.session_state:
    st.session_state["input_question"] = ""

# Display Chat History (valid emojis for Streamlit avatar)
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "✨"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# Sample Question Buttons
col1, col2 = st.columns(2)
with col1:
    if st.button("Depreciation & GST Problem", use_container_width=True):
        st.session_state["input_question"] = (
            "A company buys a machine for ₹2,40,000. Its value depreciates by 15% in the first year, "
            "12% in the second year, and 10% in the third year (each on the remaining value). "
            "At the end of Year 3, they sell it for 8% more than its depreciated value, and pay 18% GST "
            "on the profit over the depreciated value. What is the exact final amount they receive after GST?"
        )
        st.rerun()
with col2:
    if st.button("Divisibility Sum Problem", use_container_width=True):
        st.session_state["input_question"] = (
            "Calculate the exact sum of all positive integers from 1 to 1,000 that are divisible "
            "by either 7 or 11, but NOT divisible by both."
        )
        st.rerun()

# Question Input & Solve Button
question = st.text_area(
    "Enter your question:",
    value=st.session_state["input_question"],
    height=105,
    placeholder="Type a math word problem or factual question...",
)

if st.button("Solve", type="primary"):
    if question.strip():
        st.session_state["input_question"] = question
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="👤"):
            st.markdown(question)

        with st.spinner("Calculating..."):
            result = assistant_agent.invoke(
                {"messages": [{"role": "user", "content": question}]}
            )

            raw_content = result["messages"][-1].content
            if isinstance(raw_content, list):
                response = "".join(
                    block["text"]
                    for block in raw_content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            else:
                response = str(raw_content)

        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant", avatar="✨"):
            st.markdown(response)
    else:
        st.warning("Please enter a question.")
