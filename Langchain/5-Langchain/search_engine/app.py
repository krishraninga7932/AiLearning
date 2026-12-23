import os
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
import arxiv
from langchain_core.tools import tool
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

load_dotenv()

st.set_page_config(page_title="AI Search Engine", page_icon="🔎")
st.title("🔎 LangChain - Chat with Search")
st.caption("Powered by Groq + DuckDuckGo, Arxiv, and Wikipedia.")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input(
    "Enter your Groq API Key:",
    type="password",
    value=os.getenv("GROQ_API_KEY", "")
)

@tool
def arxiv_search(query: str) -> str:
    """Search arXiv for research papers by title, keyword, or paper ID (e.g., 1706.03762)."""
    import urllib.request
    import xml.etree.ElementTree as ET

    query = query.strip()
    if query.replace(".", "").isdigit():
        url = f"https://export.arxiv.org/api/query?id_list={query}&max_results=1"
    else:
        url = f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote(query)}&max_results=1"

    with urllib.request.urlopen(url) as response:
        xml_data = response.read()

    root = ET.fromstring(xml_data)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        return "No papers found on arXiv."

    title = entry.find("atom:title", ns).text.strip()
    summary = entry.find("atom:summary", ns).text.strip()
    return f"Title: {title}\nSummary: {summary[:500]}"


wiki_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)

search = DuckDuckGoSearchRun(name="Search")

tools = [search, arxiv_search, wiki]

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hi, I'm a chatbot who can search the web. How can I help you?"
        }
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input(placeholder="What is Machine Learning?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    if not api_key:
        st.warning("Please enter your Groq API Key in the sidebar first.")
        st.stop()

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="openai/gpt-oss-120b",
        streaming=True
    )

    search_agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a helpful AI research assistant. "
            "Use Search (DuckDuckGo) for web/current info, "
            "arxiv for research papers, and wikipedia for general topics."
        )
    )

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        final_answer = ""

        for chunk in search_agent.stream(
            {"messages": [HumanMessage(content=prompt)]},
            stream_mode="values"
        ):
            latest_msg = chunk["messages"][-1]

            if hasattr(latest_msg, "tool_calls") and latest_msg.tool_calls:
                tool_names = ", ".join(tc["name"] for tc in latest_msg.tool_calls)
                status_placeholder.info(f"Using tool: **{tool_names}**...")
            elif latest_msg.type == "ai" and latest_msg.content:
                final_answer = latest_msg.content

        status_placeholder.empty()
        st.write(final_answer)
        st.session_state.messages.append({"role": "assistant", "content": final_answer})
