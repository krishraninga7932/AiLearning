from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model
from IPython.display import Image,display
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from langgraph.checkpoint.memory import InMemorySaver
import os
from dotenv import load_dotenv
load_dotenv()


# llm=ChatGroq(model="openai/gpt-oss-120b")
llm=init_chat_model("openai/gpt-oss-120b",model_provider="groq")



class State(TypedDict):
    messages:Annotated[list,add_messages]



def chatbot(state:State):
    return {"messages":[llm.invoke(state["messages"])]}


graph_builder=StateGraph(State)

# Adding Node   
graph_builder.add_node("llmchatbot",chatbot)
# Adding Edges
graph_builder.add_edge(START,"llmchatbot")
graph_builder.add_edge("llmchatbot",END)

# compile graph
graph=graph_builder.compile()


# visualize the graph
# try:
#     display(Image(graph.get_graph().draw_mermaid_png()))
# except Exception:
#     pass


res=graph.invoke({"messages":"Hi"})
# print(res)


# for event in graph.stream({"messages":"Hi how are you?"}):
#     for value in event.values():
#         print(value["messages"][-1].content)


# tavily
tool=TavilySearch(max_results=2)
# print(tool.invoke("What is weather in surat now?"))


# custom function
def multiply(a: int, b: int) -> int:
    """Multiply two integers.

    Args:
        a: First integer.
        b: Second integer.

    Returns:
        The product of the two integers.
    """
    return a * b
    
tools=[tool,multiply]

llm_with_tool=llm.bind_tools(tools)

# print(llm_with_tool)


# Node definition
def tool_calling_llm(state:State):
    return{"messages":[llm_with_tool.invoke(state["messages"])]}



builder=StateGraph(State)
builder.add_node("tool_calling_llm",tool_calling_llm)
builder.add_node("tools",ToolNode(tools))


# add edges
builder.add_edge(START,"tool_calling_llm")
builder.add_conditional_edges("tool_calling_llm",tools_condition)
builder.add_edge("tools","tool_calling_llm")


# compile the graph
memory=InMemorySaver()
graph=builder.compile(checkpointer=memory)
config={
    "configurable":{
        "thread_id":"1"
    }
}


display(Image(graph.get_graph().draw_mermaid_png()))


res=graph.invoke({"messages":"My name is Krish"},config=config)

for m in res['messages']:
    m.pretty_print()

res=graph.invoke({"messages":"What is my name?"},config=config)

for m in res['messages']:
    m.pretty_print()


# streaming
config={
    "configurable":{
        "thread_id":"2"
    }
}

for chunk in graph.stream({"messages":"Hi,My name is Krish and i like cricket"},config,stream_node="updates"):
    print("chunk:",chunk)

for chunk in graph.stream({"messages":"Hi,My name is Krish and i like cricket"},config,stream_node="values"):
    print("chunk:",chunk)

