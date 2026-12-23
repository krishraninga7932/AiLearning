import os
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
models=init_chat_model("groq:openai/gpt-oss-120b")

for chunk in models.stream(":Write a 1000 words para for who are u?"):
    print(chunk.text,end="",flush=True)


@tool
def get_weather(location:str)->str:
    """Get weather for the location"""
    return f"It's sunny in {location}"

model_with_tools=models.bind_tools([get_weather])

response=model_with_tools.invoke("What's the weather in Mumbai?")
print(response)
for tool_call in response.tool_calls:
    print(f"Tool: {tool_call['name']}")
    print(f"Args: {tool_call['args']}")


# step 1 : model generates tool calls
messages=[{"role":"user","content":"What's the weather in Mumbai?"}]
ai_msg=model_with_tools.invoke(messages)
messages.append(ai_msg)

# step 2: Execute tools and collect results
for tool_call in ai_msg.tool_calls:
    # Execute tools with generated arguments
    tool_result=get_weather.invoke(tool_call)
    messages.append(tool_result)

# step 3: Pass results back to model for final response
final_response=model_with_tools.invoke(messages)
print(final_response.text)