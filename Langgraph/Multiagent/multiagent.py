# # simple multi ai agent architecture
# import os
# from typing import TypedDict,Annotated,List,Literal
# from langchain_core.messages import BaseMessage,HumanMessage,AIMessage,SystemMessage
# from langchain_core.tools import tool
# from langchain_community.tools.tavily_search import TavilySearchResults
# from langgraph.graph import StateGraph, END, MessagesState
# from langgraph.prebuilt import create_react_agent, ToolNode
# from langgraph.checkpoint.memory import MemorySaver
# from langchain_groq import ChatGroq
# from langchain.chat_models import init_chat_model
# from dotenv import load_dotenv
# load_dotenv()


# os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

# class AgentState(MessagesState):
#     next_agent:str # which agent should go next
    
    
# # create simple tools
# @tool
# def search_web(query:str)->str:
#     """Search the web for information."""
#     # using tavily web search
#     search=TavilySearchResults(max_results=1)
#     results=search.invoke(query)
#     return str(results)


# @tool
# def write_summary(content:str)->str:
#     """Write a summary of the provided content."""
#     summary=f"Summary of findings:\n\n{content[:500]}..."
#     return summary


# llm=init_chat_model("openai/gpt-oss-120b",model_provider="groq")

# # researcher agent
# def researcher_agent(state:AgentState):
#     """Researcher agent that searches for information."""
#     messages=state["messages"]

#     # add system message for context
#     system_msg=SystemMessage(content="You are a research assistant. Use the search web_tool to find information about user's request.")

#     # call llm with tools
#     researcher_llm=llm.bind_tools([search_web])
#     response=researcher_llm.invoke([system_msg]+messages)

#     # return the response and route to writer
#     return{
#         "messages":[response],
#         "next_agent":"writer"
#     }
    

# def writer_agent(state:AgentState):
#     """Writer agent that creates summaries"""
#     messages=state["messages"]

#     # add system message
#     system_msg=SystemMessage(content="You are a technical writer. Review the conversation and create a clear, concise summary of the findings.")

#     # simple compeletion without tools
#     response=llm.invoke([system_msg]+messages)

#     return{
#         "messages":[response],
#         "next_agent":"end"
#     }
    
    
# # tool executer node
# def execute_tools(state:AgentState):
#     """Execute any pending tool calls"""
#     messages=state["messages"]
#     last_message=messages[-1]

#     # check if there are tool calls to execute 
#     if hasattr(last_message,"tool_calls") and last_message.tool_calls:
#         # create tool node and execute
#         tool_node=ToolNode([search_web,write_summary])
#         response=tool_node.invoke(state)
#         return response
    
#     return state

    
# # minimal working example with real llm
# # build graph
# workflow=StateGraph(AgentState)

# # add nodes
# workflow.add_node("researcher",researcher_agent)
# workflow.add_node("tools", execute_tools)

# workflow.add_node("writer",writer_agent)
# # define flow
# workflow.set_entry_point("researcher")
# workflow.add_edge("researcher","tools")
# workflow.add_edge("tools", "writer")
# workflow.add_edge("writer",END)
# final_workflow=workflow.compile()
# print(final_workflow)

# res=final_workflow.invoke({"messages":"Research about the usecase of agentic ai in business"})
# print(res)






# supervise multi ai agent architecture
from typing import TypedDict, Annotated, List, Literal, Dict, Any
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage, SystemMessage
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
import random
from datetime import datetime


# class SupervisorState(MessagesState):
#     """State for the supervisor multi-agent system"""
#     current_agent:str=""
#     task_assignments:Dict[str,List[str]]={}
#     agent_outputs:Dict[str,Any]={}
#     workflow_stage:str="initial"
#     iteration_count:int=0
#     max_iterations:int=10
#     final_output:str=""

class SupervisorState(MessagesState):
    """State for the multi-agent system"""
    next_agent:str=""
    recearch_data:str=""
    analysis:str=""
    final_report:str=""
    task_compelete:bool=False
    current_task:str=""



# supervisor with groq llm

def create_supervisor_chain():
    """Creates the supervisor decision chain"""
    supervisor_prompt=ChatPromptTemplate.from_messages([
        ("system","""
            You are a supervisor managing a team of agents:

            1. Researcher - Gathers information and data
            2. Analyst - Analyzes data and provides insights
            3. Writer - Creates reports and summaries

            Based on the current state and conversation, decide which agent should work next. If the task is compelete, respond with 'DONE'.
            
            Current state:
            - Has research data: {has_research}
            - Has analysis: {has_analysis}
            - Has report: {has_report}

            Respond with only the agent name (researcher/analyst/writer) or 'DONE'.
         """),("human","{task}")
    ])
    return supervisor_prompt | llm


def supervisor_agent(state: SupervisorState)->Dict:
    """Supervisor decides next agent using GROQ LLM"""

    messages=state["messages"]
    task=messages[-1].content if messages else "No task"

    # check whats been compeleted
    has_research=bool(state.get("research_data",""))
    has_analysis=bool(state.get("analysis",""))
    has_report=bool(state.get("final_report",""))

    # Get LLM decision
    chain=create_supervisor_chain()
    decision=chain.invoke({
        "task":task,
        "has_research":has_research,
        "has_analysis":has_analysis,
        "has_report":has_report
    })
    
    # parse decision
    decision_text=decision.content.strip().lower()
    print(decision_text)

    #determine next agent
    if "done" in decision_text or has_report:
        next_agent="end"
        supervisor_msg="Supervisor: All tasks compelete! Great work team."
    elif "researcher" in decision_text or not has_research:
        next_agent="researcher"
        supervisor_msg="Supervisor: Let's start with research. Assigning to Researcher..."
    elif "analyst" in decision_text or (has_research and not has_analysis):
        next_agent="analyst"
        supervisor_msg="Supervisor: Research done. Time for analysis. Assigning to Analyst..."
    elif "writer" in decision_text or (has_analysis and not has_report):
        next_agent="writer"
        supervisor_msg="Supervisor: Analysis compelete. Let's create the report. Assigning to Writer..."
    else:
        next_agent="end"
        supervisor_msg="Supervisor: Task seems compelete."
    
    return{
        "messages":[AIMessage(content=supervisor_msg)],
        "next_agent":next_agent,
        "current_task":task
    }


# research agent
def researcher_agent(state:SupervisorState)->Dict:
    """Research uses Groq to gather information"""

    task=state.get("current_task","research_topic")

    # create research prompt
    research_prompt=f"""As a research specialist, provide comprehensive information about: {task}

    Include:
    1. Key facts and background
    2. Current trends or developments
    3. Important statistics or data points
    4. Notable examples or case studies

    Be concise but thorough.        
    """

    # get research from llm
    research_response=llm.invoke([HumanMessage(content=research_prompt)])
    research_data=research_response.content

    # create agent message
    agent_message=f"Researcher: I've compeleted the research on '{task}'.\n\nKey findings:\n{research_data}"

    return{
        "messages":[AIMessage(content=agent_message)],
        "research_data":research_data,
        "next_agent":"supervisor"
    }


# Analyst agent
def analyst_agent(state: SupervisorState) -> Dict:
    """Analyst uses research data to generate insights."""

    task = state.get("current_task", "")
    research_data = state.get("research_data", "")

    analysis_prompt = f"""
    You are a business analyst.

    Analyze the research below for the task:

    Task:
    {task}

    Research:
    {research_data}

    Provide:
    1. Important insights
    2. Key opportunities
    3. Possible risks
    4. Business implications
    5. Recommendations

    Be clear and concise.
    """

    analysis_response = llm.invoke([
        HumanMessage(content=analysis_prompt)
    ])

    analysis = analysis_response.content

    agent_message = f"""
Analyst: I've completed the analysis for '{task}'.

Insights:
{analysis}
"""

    return {
        "messages": [AIMessage(content=agent_message)],
        "analysis": analysis,
        "next_agent": "supervisor"
    }


# agent 3
def writer_agent(state:SupervisorState)->Dict:
    """Writer uses groq to create final report"""

    research_data=state.get("research_data","")
    analysis=state.get("analysis","")
    task=state.get("current_task","")

    # create writing prompt
    writing_prompt=f"""As a proffessional writer, create an executive report based on:
    
    Task:{task}
    Research Findings:
    {research_data[:1000]}
    Analysis:
    {analysis[:1000]}

    Create a well_structured report with:
    1. Executive Summary
    2. Key Findings
    3. Analysis & Insights
    4. Recommendations
    5. Conclusions

    Keep it proffessional and concise."""

    # get report from llm
    report_response=llm.invoke([HumanMessage(content=writing_prompt)])
    report=report_response.content

    # create final formatted report
    final_report=f"""
        FINAL REPORT {'='*50}
        Generated:{datetime.now().strftime('%Y-%m-%d %H:%M')}
        Topic:{task}
        {'='*50}

        {report}
        {'='*50}
        Report compiled by Multi-Agent AI System powered by Groq
    """
    
    return{
        "messages":[AIMessage(content=f"Writer: Report compelete! See below for the full document")],
        "final_report":final_report,
        "next_agent":"supervisor",
        "task_compelete":True
    }
    
 

# router function 
def router(state:SupervisorState)->Literal["supervisor","researcher","analyst","writer","__end__"]:
    """Routes to next agent based on state"""

    next_agent=state.get("next_agent","supervisor")

    if next_agent=="end" or state.get("task_compelete",False):
        return END
    if next_agent in ["supervisor","researcher","analyst","writer"]:
        return next_agent

    return "supervisor"

    
# create workflow
workflow=StateGraph(SupervisorState)

# add notes
workflow.add_node("supervisor",supervisor_agent)
workflow.add_node("researcher",researcher_agent)
workflow.add_node("analyst",analyst_agent)
workflow.add_node("writer",writer_agent)
 

# set entry point
workflow.set_entry_point("supervisor")

# add routing
for node in ["supervisor","researcher","analyst","writer"]:
    workflow.add_conditional_edges(
        node,
        router,
        {
            "supervisor":"supervisor",
            "researcher":"researcher",
            "analyst":"analyst",
            "writer":"writer",
            END:END
        }
    )

graph=workflow.compile()   

res=graph.invoke(HumanMessage(content="What are the benefits and risks of AI in healthcare?"))
print(res)


