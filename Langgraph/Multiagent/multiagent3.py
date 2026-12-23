from typing import TypedDict,Annotated
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage,SystemMessage
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch
import os
from dotenv import load_dotenv
load_dotenv()

llm = init_chat_model(
    "openai/gpt-oss-120b",
    model_provider="groq"
)


search_tool=TavilySearch(max_results=2)


class TravelState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]
    research_data:str
    budget_data:str
    preference_data:str
    next_agent:str
    completed_agents:list[str]
    days:int




def supervisor_agent(state: TravelState):

    completed = state.get("completed_agents", [])

    has_research = "researcher" in completed
    has_budget = "budget" in completed
    has_preference = "preference" in completed

    if not has_research:
        decision = "researcher"

    elif not has_budget:
        decision = "budget"

    elif not has_preference:
        decision = "preference"

    else:
        decision = "writer"

    print("Supervisor decision:", decision)

    return {
        "next_agent": decision
    }


def research_agent(state:TravelState):
    query=state["messages"][0].content
    result=search_tool.invoke(query)
    research=f"""
        Tavily research for: {query}
        Web research: {result}
    """
    
    return{
        "messages":[HumanMessage(content=research)],
        "research_data":research,
        "completed_agents":state.get("completed_agents",[])+["researcher"]
    }


def budget_agent(state:TravelState):
    query=state["messages"][0].content    
    res=llm.invoke([
        HumanMessage(
            content=f"""
                You are a travel budget specialist.

                Based on the user's travel request, create
                an estimated budget.

                Include:
                1. Accommodation
                2. Food
                3. Transportation
                4. Activities
                5. Miscellaneous expenses
                6. Estimated total

                User request:
                {query}
                Give the amounts in Indian Ruppees (₹). 
            """
            
        )
    ])
    print("Budget agent running")
    return{
        "messages":[res],
        "budget_data":res.content,
        "completed_agents":state.get("completed_agents",[])+["budget"]
    }


def preference_agent(state:TravelState):
    query=state["messages"][0].content

    res=llm.invoke([
        HumanMessage(
            content=f"""
                You are a travel preference specialist.

                Analyze the user's travel request and identify their preferences.

                Identify:

                1. Type of trip
                2. Main interests
                3. Food preferences
                4. Budget preference
                5. Preferred activities
                6. Any special requirements
                
                User requesgt:{query}
                If something is not specified, make a reasonable assumption.
            """
        )
    ])
    
    print("Preference agent running")

    return{
        "messages":[res],
        "preference_data":res.content,
        "completed_agents":state.get("completed_agents",[])+["preference"]
    }

    

def writer_agent(state:TravelState):
    research=state["research_data"]
    budget=state["budget_data"]
    preference=state["preference_data"]
    days=state["days"]
    
    res=llm.invoke([
        HumanMessage(
            content=f"""
                You are a professional travel planner.

                Create a travel itinerary for EXACTLY {days} days.

                IMPORTANT:
                - The itinerary must contain exactly {days} days.
                - Do not create 5 days unless days = 5.
                - Do not add extra days.
                - Do not assume a default trip length.

                RESEARCH:{research}
                BUDGET:{budget}
                TRAVEL PREFERENCES:{preference}
                Create a clear itinerary containing:

                1. Exactly {days} day-by-day plan
                2. Places to visit
                3. Activities
                4. Estimated daily expenses
                5. Total estimated budget
                6. Useful travel tips

                Keep the response practical and easy to understand.
                Return exactly {days} days.
            """
        )
    ])
    print("Writing agent running")
    return{
        "messages":[res]
    }


def route_agent(state:TravelState):
    return state["next_agent"]




workflow=StateGraph(TravelState)
workflow.add_node("supervisor",supervisor_agent)
workflow.add_node("researcher",research_agent)
workflow.add_node("budget",budget_agent)
workflow.add_node("writer",writer_agent)
workflow.add_node("preference",preference_agent)


# for running both budget and researcher independently
workflow.add_edge(START,"supervisor")
workflow.add_conditional_edges(
    "supervisor",
    route_agent,
    {
        "researcher": "researcher",
        "budget": "budget",
        "preference": "preference",
        "writer": "writer"
    }
)


workflow.add_edge("researcher", "supervisor")
workflow.add_edge("budget", "supervisor")
workflow.add_edge("preference", "supervisor")

workflow.add_edge("writer",END)

graph=workflow.compile()


def plan_trip(user_request: str,days:int):

    response = graph.invoke({
        "messages": [
            HumanMessage(content=user_request)
        ],
        "days":days
    })

    return response

# if __name__ == "__main__":

#     response = plan_trip(
#         "Plan a 5-day trip to Dwarka"
#     )

#     print("\nFINAL OUTPUT:")
#     print(response["messages"][-1].content)

    




