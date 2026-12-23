import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os 
from dotenv import load_dotenv
load_dotenv()


# langsmith tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="Q&A chatbot with Groq Ai"

# prompt template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please response to the user queries."),
        ("user","Question:{question}")
    ]
)

def generate_response(question,api_key,llm,temperature,max_tokens):
    model=ChatGroq(
        model=llm,
        groq_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens
    )
    
    output_parser=StrOutputParser()
    chain=prompt|model|output_parser
    answer=chain.invoke({'question':question})

    return answer


# title of the app
st.title("Enhanced Q&A Chatbot with Groq")

# sidebar for settings
st.sidebar.title("Settings")
api_key=st.sidebar.text_input("Enter your Groq ai api key:",type="password")

# dropdown to select various open ai models
llm = st.sidebar.selectbox(
    "Select a Groq AI model",
    [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.6-27b",
        "allam-2-7b"
    ]
)

# adjust reponse parameter
temperature=st.sidebar.slider("Temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens=st.sidebar.slider("Max Tokens",min_value=50,max_value=300,value=150)

# main interface
st.write("Go ahead and ask any question")
user_input=st.text_input("You:")

if user_input:
    response=generate_response(user_input,api_key,llm,temperature,max_tokens)
    st.write(response)
else:
    st.write("Please provide the query")
