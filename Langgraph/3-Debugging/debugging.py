from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import START,END
from langgraph.graph.state import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
from langchain.chat_models import init_chat_model
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"


llm = init_chat_model(
    model="openai/gpt-oss-120b",
    model_provider="groq"
)




class State(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]


# graph with tool call
@tool
def add(a:float,b:float):
    """Add two numbers"""
    return a+b

tools=[add]
tool_node=ToolNode([add])

llm_with_tool=llm.bind_tools([add])

def call_llm_model(state:State):
    return {"messages":[llm_with_tool.invoke(state["messages"])]}

# ==========
builder=StateGraph(State)
builder.add_node("call_llm_model",call_llm_model)
builder.add_node("tools",ToolNode(tools))


# START
builder.add_edge(START, "call_llm_model")

# add edges
builder.add_edge("tools",END)
# compile the graph
graph=builder.compile()

from IPython.display import Image,display
display(Image(graph.get_graph().draw_mermaid_png()))

response=graph.invoke({"messages":"What is 2323 plus 2323.use tool to calculate it and name which tool u have used"})
print(response)