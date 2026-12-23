# Arxiv Research
# tools creation

from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper,ArxivAPIWrapper

api_wrapper_wiki=WikipediaAPIWrapper(top_k_results=2,doc_content_chars_max=250)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper_wiki)
print("Ganesh",wiki.name)

api_wrapper_arxiv=ArxivAPIWrapper(top_k_results=2,doc_content_chars_max=250)
arxiv=ArxivQueryRun(api_wrapper=api_wrapper_arxiv)
print("Ganesh",arxiv.name)

tools=[wiki,arxiv]


# custom tools[RAG TOOL]
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools.retriever import create_retriever_tool

loader=WebBaseLoader("https://docs.smith.langchain.com/")
docs=loader.load()
text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
documents=text_splitter.split_documents(docs)

# create embedding
embeddings=HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
)
vectorDB=FAISS.from_documents(documents,embeddings)
retriever=vectorDB.as_retriever()


# creating tool for my agent
retriever_tool=create_retriever_tool(
    retriever,
    "ganeshji-search",
    "Search any information about Ganeshji."
)

print(retriever_tool.name)