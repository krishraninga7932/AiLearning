from typing import TypedDict,Annotated
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage,BaseMessage
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch
import os
from dotenv import load_dotenv
load_dotenv()

llm=init_chat_model("openai/gpt-oss-120b",model_provider="groq")



class AgentState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]
    next_agent:str

search_tool=TavilySearch(max_results=2)



# supervisor
def supervisor_agent(state:AgentState):
    last_message=state["messages"][-1].content
    response=llm.invoke([
        HumanMessage(
             content=f"""
                You are a supervisor managing three agents:

                1. researcher - gathers information
                2. analyst - analyzes information
                3. writer - creates the final response

                Based on the current task, decide which agent should work next.

                Respond with ONLY one word:

                researcher
                analyst
                writer

                Task:
                {last_message}
                """
        )
    ])
    decision=response.content.strip().lower()
    print("Supervisor decision:",decision)
    return{
        "next_agent":decision
    }
    
    


# research agent
def research_agent(state:AgentState):
    query=state["messages"][0].content
    result=search_tool.invoke(query)
    research=f"""
        Research results for: {query}  {result}
    """
    print(" Researcher running...")
    return {
        "messages":[
            HumanMessage(content=research)
        ]
    }
    
    
# analyst agent
def analyst_agent(state:AgentState):
    research=state["messages"][-1].content
    response=llm.invoke([
        HumanMessage(
            content=f"""
                You are an expert analyst.

                Analyze the following research.

                Identify:
                1. Important findings
                2. Key benefits
                3. Potential challenges
                4. Important insights

                Research:
                {research}
            """
            
        )
    ])
    print(" Analyst running...")
    return{
        "messages":[response]
    }




# writer agent
def writer_agent(state:AgentState):

    research=state["messages"][1].content
    analysis=state["messages"][-1].content
    

    response=llm.invoke([
        HumanMessage(
            content=f"""
                You are a professional writer.

            Create a clear and concise final answer using
            the research and analysis below.

            Research:
            {research}

            Analysis:
            {analysis}
            """
            
        )
    ])
    print(" Writer running...")
    return{
        "messages":[response]
    }



def route_agent(state:AgentState):
    return state["next_agent"]




workflow=StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("researcher",research_agent)
workflow.add_node("analyst",analyst_agent)
workflow.add_node("writer",writer_agent)

workflow.add_edge(START,"supervisor")
workflow.add_conditional_edges(
    "supervisor",
    route_agent,
    {
        "researcher":"researcher",
        "analyst":"analyst",
        "writer":"writer"
    }
)
workflow.add_edge("researcher","supervisor")
workflow.add_edge("analyst","supervisor")
workflow.add_edge("writer",END)

graph=workflow.compile()

response=graph.invoke({
    "messages":[
        HumanMessage(
            content="What are the uses of AI in healthcare?"
        )
    ]
})

for message in response["messages"]:
    print("=" * 60)
    print(type(message).__name__)
    message.pretty_print()

    










