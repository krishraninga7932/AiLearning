import os
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage,HumanMessage,AIMessage,ToolMessage
from dotenv import load_dotenv
load_dotenv()


os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
models=init_chat_model("groq:openai/gpt-oss-120b")

# messages=[
#     SystemMessage("You are a poetry expert"),
#     HumanMessage("Write a poem on AI"),
# ]

# res=models.invoke(messages)
# print(res.content)


# messages=[
#     SystemMessage("You are an intelligent AI assistant which helps very much in coding"),
#     HumanMessage("Write the code for pallindrome number in python")
# ]

# res=models.invoke(messages)
# # print(res.content)

# # message metadata
# human_msg=HumanMessage(
#     content="Hi hown are you",
#     name="Krish",
#     id="123"
# )

# res=models.invoke([
#     human_msg
# ])
# # print(res)

# ai_msg=AIMessage("Hi how are you user")

# messages=[
#     ai_msg,
#     SystemMessage("You are helpful assitant"),
#     HumanMessage("Whats 5+3")
# ]

# res=models.invoke(messages)
# print(res.content)

# tools
ai_message=AIMessage(
    content=[],
    tool_calls=[{
        "name":"get_weather",
        "args":{"location":"San Francisco"},
        "id":"call_123"
    }]
)

weather_result="Sunny, 72 F"
tool_message=ToolMessage(
    content=weather_result,
    tool_call_id="call_123"
)

messages=[
    HumanMessage("Whats the weather in San Francisco?"),
    ai_message,
    tool_message,
]

response=models.invoke(messages)
print(response.content)