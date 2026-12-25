import os
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
from sqlalchemy import create_engine, inspect
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent, SQLDatabaseToolkit
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain_groq import ChatGroq

# Load environment variables from .env
load_dotenv()

# ---------------------------------------------------------
# 1. Page Config & Obsidian-Mint Dark Theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="QueryPulse • AI SQL Workspace",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* Obsidian base & subtle ambient glow */
        .stApp {
            background: radial-gradient(circle at 15% 0%, rgba(124, 58, 237, 0.12), transparent 35%),
                        radial-gradient(circle at 85% 10%, rgba(0, 229, 160, 0.08), transparent 30%),
                        #090B10;
            color: #E2E8F0;
        }
        /* Remove top grey header bar */
        header[data-testid="stHeader"] {
            background: #090B10 !important;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }
        /* Remove bottom grey chat container */
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div {
            background: #090B10 !important;
        }
        /* Sleek dark chat input box */
        div[data-testid="stChatInput"] {
            background-color: #111622 !important;
            border: 1px solid rgba(0, 229, 160, 0.25) !important;
            border-radius: 14px !important;
        }
        /* Proper top padding so title never cuts off */
        .block-container {
            padding-top: 3.2rem !important;
            padding-bottom: 2.5rem;
            max-width: 1080px;
        }
        /* Sidebar obsidian surface */
        section[data-testid="stSidebar"] {
            background-color: #0D111A;
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }
        /* Status pill */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.28rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            background: rgba(0, 229, 160, 0.10);
            color: #00E5A0;
            border: 1px solid rgba(0, 229, 160, 0.30);
            margin-bottom: 0.6rem;
        }
        .status-badge.error {
            background: rgba(244, 63, 94, 0.12);
            color: #FB7185;
            border-color: rgba(244, 63, 94, 0.35);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #F8FAFC 0%, #00E5A0 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.15rem;
        }
        .hero-sub {
            color: #94A3B8;
            font-size: 0.95rem;
            margin-bottom: 1.25rem;
        }
        /* Sleek dark buttons */
        div.stButton > button {
            background-color: #131926;
            color: #E2E8F0;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            font-size: 0.86rem;
            font-weight: 500;
            transition: all 0.18s ease;
        }
        div.stButton > button:hover {
            background-color: rgba(0, 229, 160, 0.10);
            border-color: #00E5A0;
            color: #00E5A0;
            transform: translateY(-1px);
        }
        /* Chat message cards */
        div[data-testid="stChatMessage"] {
            background-color: rgba(17, 22, 34, 0.72);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        /* Expander styling */
        div[data-testid="stExpander"] {
            background-color: #0F1420;
            border: 1px solid rgba(124, 58, 237, 0.25);
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

LOCALDB = "USE_LOCALDB"
MYSQL = "USE_MYSQL"

# ---------------------------------------------------------
# 2. Load API Key Securely from .env
# ---------------------------------------------------------
api_key = os.getenv("GROQ_API_KEY", "").strip()

# ---------------------------------------------------------
# 3. Sidebar: Source Switcher, Model & Controls
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ QueryPulse")
    st.caption("Natural language SQL workspace")

    st.markdown("#### Database")
    db_mode = st.segmented_control(
        "Database Source",
        options=["SQLite", "MySQL"],
        default="SQLite",
        label_visibility="collapsed",
        width="stretch",
    )

    mysql_host = mysql_user = mysql_password = mysql_db = None
    if db_mode == "MySQL":
        db_uri = MYSQL
        c1, c2 = st.columns([1.6, 1])
        with c1:
            mysql_host = st.text_input("Host", value=os.getenv("MYSQL_HOST", "localhost:3306"))
        with c2:
            mysql_user = st.text_input("User", value=os.getenv("MYSQL_USER", "root"))
        mysql_password = st.text_input(
            "Password",
            value=os.getenv("MYSQL_PASSWORD", ""),
            type="password",
            placeholder="MySQL password",
        )
        mysql_db = st.text_input("Database", value=os.getenv("MYSQL_DB", "student"))
    else:
        db_uri = LOCALDB

    st.divider()
    st.markdown("#### Model")
    model_name = st.selectbox(
        "Model",
        options=[
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
        ],
        index=0,
        label_visibility="collapsed",
        help="Switch models if you hit a Groq rate limit.",
    )

    st.divider()
    b1, b2 = st.columns(2)
    with b1:
        clear_clicked = st.button("New Chat", icon=":material/add_comment:", use_container_width=True)
    with b2:
        refresh_clicked = st.button("Refresh", icon=":material/refresh:", use_container_width=True)

    if refresh_clicked:
        st.cache_resource.clear()
        st.rerun()

# ---------------------------------------------------------
# 4. Header & API Key Check
# ---------------------------------------------------------
st.markdown("<div class='hero-title'>QueryPulse SQL Workspace</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-sub'>Click any table or prompt below, or ask in plain English.</div>",
    unsafe_allow_html=True,
)

if not api_key:
    st.markdown("<span class='status-badge error'>● Missing GROQ_API_KEY in .env</span>", unsafe_allow_html=True)
    st.error("Add `GROQ_API_KEY=gsk_...` to your `.env` file in the project folder and refresh.")
    st.stop()

# ---------------------------------------------------------
# 5. Cached Database Connection
# ---------------------------------------------------------
@st.cache_resource(ttl="2h")
def configure_db(db_uri, mysql_host=None, mysql_user=None, mysql_password=None, mysql_db=None):
    if db_uri == LOCALDB:
        dbfilepath = (Path(__file__).parent / "student.db").absolute()
        if not dbfilepath.exists():
            raise FileNotFoundError(f"student.db not found at {dbfilepath}")
        creator = lambda: sqlite3.connect(f"file:{dbfilepath}?mode=ro", uri=True)
        engine = create_engine("sqlite:///", creator=creator)
        return SQLDatabase(engine), engine
    else:
        if not (mysql_host and mysql_user and mysql_password and mysql_db):
            raise ValueError("Enter MySQL host, user, password, and database name in the sidebar.")
        engine = create_engine(
            f"mysql+mysqlconnector://{mysql_user}:{mysql_password}@{mysql_host}/{mysql_db}"
        )
        with engine.connect():
            pass
        return SQLDatabase(engine), engine

try:
    if db_uri == MYSQL:
        db, engine = configure_db(db_uri, mysql_host, mysql_user, mysql_password, mysql_db)
        db_label = f"MySQL • {mysql_db}"
    else:
        db, engine = configure_db(db_uri)
        db_label = "SQLite • student.db (Read-Only)"
    inspector = inspect(engine)
    tables = inspector.get_table_names()
except Exception as e:
    st.markdown("<span class='status-badge error'>● Disconnected</span>", unsafe_allow_html=True)
    st.error(f"**Connection failed:** {e}")
    st.stop()

st.markdown(f"<span class='status-badge'>● {db_label} • {len(tables)} table(s)</span>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. Session State & One-Click Sidebar Table Explorer
# ---------------------------------------------------------
if "messages" not in st.session_state or clear_clicked:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Connected! Pick a quick action below or click any table in the sidebar to inspect it without typing.",
        }
    ]
    st.session_state.editing_idx = None
    st.session_state.pending_query = None

if "editing_idx" not in st.session_state:
    st.session_state.editing_idx = None
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

with st.sidebar:
    st.divider()
    st.markdown(f"#### Tables ({len(tables)})")
    if tables:
        for t in tables:
            if st.button(f"{t}", icon=":material/table:", key=f"tbl_{t}", use_container_width=True):
                cols = [c["name"] for c in inspector.get_columns(t)]
                col_list = ", ".join(cols)
                st.session_state.pending_query = (
                    f"Run a SQL query selecting {col_list} from the {t} table (limit 20) "
                    f"and display all rows in a clean markdown table. Do not ask follow-up questions."
                )
                st.rerun()
    else:
        st.caption("No tables found.")

# ---------------------------------------------------------
# 7. LLM & SQL Agent
# ---------------------------------------------------------
llm = ChatGroq(groq_api_key=api_key, model_name=model_name, streaming=True)
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
agent = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    agent_type="tool-calling",
    handle_parsing_errors=True,
    max_iterations=6,
)

# ---------------------------------------------------------
# 8. Render Chat History with Edit & Re-run
# ---------------------------------------------------------
for idx, msg in enumerate(st.session_state.messages):
    avatar = "🧑‍💻" if msg["role"] == "user" else "⚡"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "user" and st.session_state.editing_idx == idx:
            edited_text = st.text_area(
                "Edit your prompt",
                value=msg["content"],
                key=f"edit_box_{idx}",
                label_visibility="collapsed",
                height=80,
            )
            ec1, ec2, _ = st.columns([1.2, 1, 5])
            with ec1:
                if st.button("Save & Run", icon=":material/play_arrow:", key=f"save_{idx}", use_container_width=True):
                    st.session_state.messages = st.session_state.messages[:idx]
                    st.session_state.editing_idx = None
                    st.session_state.pending_query = edited_text.strip()
                    st.rerun()
            with ec2:
                if st.button("Cancel", key=f"cancel_{idx}", use_container_width=True):
                    st.session_state.editing_idx = None
                    st.rerun()
        else:
            st.markdown(msg["content"])
            if msg["role"] == "user":
                if st.button("Edit", icon=":material/edit:", key=f"edit_btn_{idx}", type="tertiary"):
                    st.session_state.editing_idx = idx
                    st.rerun()

# ---------------------------------------------------------
# 9. Zero-Typing Quick Action Bar
# ---------------------------------------------------------
first_table = tables[0] if tables else "STUDENT"
first_cols = (
    ", ".join([c["name"] for c in inspector.get_columns(first_table)])
    if tables
    else "*"
)

quick_actions = [
    ("Show tables & counts", "List all tables and their total row counts in a markdown table."),
    (
        f"Preview {first_table}",
        f"Run a SQL query selecting {first_cols} from {first_table} (limit 10) and display the result as a clean markdown table. Do not ask follow-up questions.",
    ),
    ("Schema overview", "Describe the columns and data types of all tables in a markdown table."),
    ("Key insights", f"Query {first_table} ({first_cols}) and give me 3 quick analytical insights."),
]

q_cols = st.columns(len(quick_actions))
for col, (label, prompt) in zip(q_cols, quick_actions):
    with col:
        if st.button(label, use_container_width=True, key=f"qa_{label}"):
            st.session_state.pending_query = prompt
            st.rerun()

# ---------------------------------------------------------
# 10. Execute Query
# ---------------------------------------------------------
typed_query = st.chat_input(placeholder="Ask anything about your database...")
active_query = typed_query or st.session_state.pending_query

if active_query:
    st.session_state.pending_query = None
    st.session_state.messages.append({"role": "user", "content": active_query})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(active_query)

    with st.chat_message("assistant", avatar="⚡"):
        try:
            with st.expander("SQL & Agent Trace", expanded=False):
                st_cb = StreamlitCallbackHandler(st.container())
                response = agent.run(active_query, callbacks=[st_cb])
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        except Exception as e:
            err_text = str(e).lower()
            if "rate_limit" in err_text or "429" in err_text:
                st.warning("Rate limit reached for this model. Switch to another model in the sidebar and click **Edit → Save & Run**.")
            elif "invalid_api_key" in err_text or "401" in err_text:
                st.error("Invalid `GROQ_API_KEY` in your `.env` file.")
            else:
                st.error(f"Error: {e}")
    st.rerun()
