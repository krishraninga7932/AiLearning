from dotenv import load_dotenv
load_dotenv()
import os
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper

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



# Custom tools
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


# Hugging Face embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

loader=WebBaseLoader("https://docs.smith.langchain.com/")
docs=loader.load()
documents=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200).split_documents(docs)
vecotordb=FAISS.from_documents(documents,embeddings)
retriever=vecotordb.as_retriever()

from langchain_core.tools import create_retriever_tool
retriever_tool=create_retriever_tool(retriever,"langsmith-search","Search any information about langsmith")


tools = [wiki, arxiv,retriever_tool]

# run all this tools with agents and llm models
from langchain_groq import ChatGroq


groq_api_key=os.getenv("GROQ_API_KEY")

llm=ChatGroq(groq_api_key=groq_api_key,model_name="openai/gpt-oss-120b")

# agents
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are a helpful research assistant.

    Use Wikipedia for general knowledge.
    Use Arxiv for research papers.
    Use the LangSmith search tool for LangSmith documentation.
    Choose the appropriate tool when necessary.
    """
)

response = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is ML"
        }
    ]
})

for message in response["messages"]:
    print(message)