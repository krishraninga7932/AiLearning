import os 
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# summarization middleware
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage,SystemMessage

# Message based summarization
# agent=create_agent(
#     model=llm,
#     checkpointer=InMemorySaver(),
#     middleware=[
#         SummarizationMiddleware(
#             model=llm,
#             trigger=("messages",10), #summarize when length reaches to 10
#             keep=("messages",4) #recent top 4 messages
#         )
#     ]
# )

# Run with thread id means if one user asks whats my name than iot doesnt mix the name of other person to that particular person
# config={
#     "configurable":{"thread_id":"test-1"}
# }

# alternative test data
# questions = [
#     "Hi, my name is Krish.",
#     "I am 22 years old.",
#     "I live in Surat.",
#     "I like cricket.",
#     "My favorite color is blue.",
#     "My favorite food is pizza.",
#     "I know React.",
#     "I know Node.",
#     "What is my name?",
#     "Where do I live?",
#     "What food do I like?"
# ]

# based on length of message
# for q in questions:
#     response=agent.invoke({"messages":[HumanMessage(content=q)]},config)
#     print("=" * 60)
#     print("Question:", q)

#     print("Total Messages:", len(response["messages"]))

#     for msg in response["messages"]:
#         print(type(msg).__name__, ":", msg.content)  





# based on token size 
@tool
def search_hotels(city:str)->str:
    """Search hotels - return long response to use more tokens."""
    return f"""
    Hotels in {city}:
    1: Grand hotel - 5 star, $350/night, spa, pool,gym
    2: City Inn - 4 star, $180/night, business center
    1: Budget stay - 3 star, $75/night, free wifi"""


agent=create_agent(
    model=llm,
    tools=[search_hotels],
    checkpointer=InMemorySaver(),
    middleware=[
        SummarizationMiddleware(
            model=llm,
            trigger=("tokens",550), #summarize when token length reaches to 550
            keep=("tokens",200) #recent top 200 tokens
        )
    ]
)

config={"configurable":{"thread_id":"test-1"}}


def count_tokens(messages):
    total_chars=sum(len(str(m.content)) for m in messages)
    return total_chars # 4 chars = 1 token



# run test
cities=["paris","london","tokyo","new york","dubai","singapore"]
for city in cities:
    response=agent.invoke(
        {"messages":[HumanMessage(content=f"Find hotels in {city}")]},
        config=config
    )
    tokens=count_tokens(response["messages"])
    print(f"{city}: ~{tokens} tokens, {len(response['messages'])} messages")
    print(f"{(response['messages'])}")



