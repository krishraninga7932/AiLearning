import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
import os
from dotenv import load_dotenv
load_dotenv()


# arxiv wikipedia tool
api_wrapper_wiki = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=250
)

wiki = WikipediaQueryRun(
    api_wrapper=api_wrapper_wiki
)

api_wrapper_arxiv = ArxivAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=250
)

arxiv = ArxivQueryRun(
    api_wrapper=api_wrapper_arxiv
)


search = TavilySearch(
    max_results=3
)

st.title("Langchain - Chat with search")

    
    
    
# sidebar settings
st.sidebar.title("Settings")
api_key=st.sidebar.text_input("Enter your GROQ AI Api key:",type="password")
if "messages" in st.session_state:
    del st.session_state["messages"]
if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I'm a chatbot who can search the web. How can i help you?"}
    ]
    
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

if (prompt:=st.chat_input(placeholder="What is machine learning")) and api_key:
    st.session_state.messages.append({"role":"user","content":prompt})
    st.chat_message("user").write(prompt)
    llm=ChatGroq(groq_api_key=api_key,model_name="openai/gpt-oss-120b",streaming=True)
    tools=[search,arxiv,wiki]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful assistant."
    )

    with st.chat_message("assistant"):

        response = agent.invoke({
            "messages": st.session_state.messages
        })

        answer = response["messages"][-1].content

        st.write(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })