import streamlit as st
from pathlib import Path
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain.agents import create_agent
from langchain_community.utilities import SQLDatabase

from sqlalchemy import create_engine
import sqlite3

from langchain_groq import ChatGroq

st.set_page_config(
    page_title="AI Database Assistant"
)
st.title("AI Database Assistant")

SQLITE="SQLITE"
MYSQL="MYSQL"

database_options=[
    "SQLite",
    "MySQL"
]

selected_db=st.sidebar.radio("Choose DB",database_options)

if selected_db=="MySQL":
    print("Connect to MySQL")
else:
    print("Connect to SQLite")

    
api_key=st.sidebar.text_input(
    "Groq api key",
    type="password"
)

if selected_db=="MySQL":
    mysql_host=st.sidebar.text_input(
        "MySQL Host"
    )
    mysql_user=st.sidebar.text_input(
        "MySQL User"
    )
    mysql_pass=st.sidebar.text_input(
        "MySQL Password",
        type="password"
    )
    
    mysql_db=st.sidebar.text_input(
        "MySQL Database",
    )
    

@st.cache_resource(ttl="2h")
def configure_db(
    selected_database,
    mysql_host=None,
    mysql_user=None,
    mysql_pass=None,
    mysql_db=None
):
    if selected_database=="SQLite":
        db_path=(Path(__file__).parent/"student.db").absolute()

        engine=create_engine(
            f"sqlite:///{db_path}"
        )
        
        return SQLDatabase(engine)
    elif selected_database=="MySQL":
        if not(
            mysql_db
            and mysql_host
            and mysql_pass
            and mysql_user
        ):
            st.error("Please provide all MySQL connection details.")
            st.stop()
        engine=create_engine(
            f"mysql+mysqlconnector://"
            f"{mysql_user}:{mysql_pass}"
            f"@{mysql_host}/{mysql_db}"
        )
        
        return SQLDatabase(engine)


if selected_db=="MySQL":
    db=configure_db(
        selected_db,
        mysql_host,
        mysql_user,
        mysql_pass,
        mysql_db,
    )   
else:
    db=configure_db(selected_db)

st.write("Connected Database:", selected_db)

st.write(
    "Available Tables:",
    db.get_usable_table_names()
)

if not api_key:
    st.warning("Please enter your Groq Api Key.")
    st.stop()

llm=ChatGroq(
    groq_api_key=api_key,
    model="openai/gpt-oss-120b",
    streaming=True
)

toolkit=SQLDatabaseToolkit(
    db=db,
    llm=llm
)

agent=create_agent(
    model=llm,
    tools=toolkit.get_tools(),
    system_prompt="""
        You are an agent designed to interact with a SQL database.

    When the user asks a question about the database:

    1. Determine which tables are relevant.
    2. Inspect the relevant table schema.
    3. Generate a correct SQL query.
    4. Execute the SQL query using the available SQL tools.
    5. Return the result clearly.

    Always use the SQL database tools to answer
    questions about the database.

    Do not ask the user for the table name if
    you can determine it using the database tools.
    """   
)

if "messages" not in st.session_state:
    st.session_state.messages=[
        {
            "role":"assistant",
            "content":"How can i help you?"
        }
    ]
    
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_query=st.chat_input(
    "Ask something about your database..."
)

if user_query:
    st.session_state.messages.append({
        "role":"user",
        "content":user_query
    })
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
    st.write(answer)
st.session_state.messages.append({
    "role":"assistant",
    "content":answer
})