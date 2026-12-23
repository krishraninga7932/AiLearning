import streamlit as st
from pathlib import Path

from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent
from langchain_community.utilities import SQLDatabase


from sqlalchemy import create_engine
import sqlite3

from langchain_groq import ChatGroq


st.set_page_config(page_title="Langchain: Chat with SQL DB");
st.title("Langchain:")

LOCALDB="USE LOCALDB"
MYSQL="USE_MYSQL"

radio_opt=["Use SQLLite 3 DB-Student.db","Connect to your MYSQL DB"]

selected_opt=st.sidebar.radio(label="Choose the DB which you want to chat",options=radio_opt)

if radio_opt.index(selected_opt)==1:
    db_uri=MYSQL
    mysql_host=st.sidebar.text_input("Provide My Sql Host")
    mysql_user=st.sidebar.text_input("MYSQL User")
    mysql_password=st.sidebar.text_input("MYSQL Password",type="password")
    mysql_db=st.sidebar.text_input("MYSQL DB")
else:
    db_uri=LOCALDB

api_key=st.sidebar.text_input(label="Groq API Key",type="password")


if not db_uri:
    st.info("Please enter the databse information and uri")
    
if not api_key:
    st.info("Please add the groq api key")
    st.stop()

# LLM Model
llm=ChatGroq(groq_api_key=api_key,model_name="openai/gpt-oss-120b",streaming=True)


@st.cache_resource(ttl="2h")
def configure_db(db_uri,mysql_host=None,mysql_user=None,mysql_password=None,mysql_db=None):
    if db_uri==LOCALDB:
        dbfilepath=(Path(__file__).parent/"student.db").absolute()
        print(dbfilepath)
        creator=lambda: sqlite3.connect(f"file:{dbfilepath}?mode=ro",uri=True)
        return SQLDatabase(create_engine("sqlite:///",creator=creator))
    elif db_uri==MYSQL:
        if not (mysql_host and mysql_user and mysql_password and mysql_db):
            st.error("Please provide mysql connection details.")
            st.stop()
        return SQLDatabase(create_engine(f"mysql+mysqlconnector://{mysql_user}:{mysql_password}@{mysql_host}/{mysql_db}"))
if db_uri==MYSQL:
    db=configure_db(db_uri,mysql_host,mysql_user,mysql_password,mysql_db)
else:
    db=configure_db(db_uri)

toolkit=SQLDatabaseToolkit(db=db,llm=llm)

tools=toolkit.get_tools()
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are an agent designed to interact with a SQL database.

    Given an input question, first determine which tables are relevant.
    Then inspect the relevant tables and generate a correct SQL query.
    Execute the query using the available SQL tools.
    Finally, return the result in a clear and concise way.

    Always use the SQL database tools to answer questions about the database.
    Do not ask the user for the table name if you can determine it using
    the database tools.
    """
)

if "messages" not in st.session_state or st.sidebar.button("Clear message history"):
    st.session_state["messages"]=[{"role":"assistant","content":"How can i help you?"}]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_query=st.chat_input(placeholder="Ask anything from the database")

if user_query:
    st.session_state.messages.append({"role":"user","content":user_query})
    st.chat_message("user").write(user_query)

    with st.chat_message("assistant"):
        response=agent.invoke({
            "messages":[
                {
                    "role":"user",
                    "content":user_query
                }
            ]
        })
        answer=response["messages"][-1].content
        st.session_state.messages.append({
            "role":"assistant",
            "content":answer
        })
        
        st.write(answer)