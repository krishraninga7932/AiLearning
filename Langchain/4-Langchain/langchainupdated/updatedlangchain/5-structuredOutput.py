import os
from langchain.chat_models import init_chat_model
from pydantic import BaseModel,Field
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()


os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
models=init_chat_model("groq:openai/gpt-oss-120b")

# class Movie(BaseModel):
#     title:str=Field(description="The title of the movie")
#     year:int=Field(description="This year the movie was released")
#     director:str=Field(description="The director of the movie")
#     ratings:float=Field(description="The movies ratings out of 10")

# model_with_structure=models.with_structured_output(Movie)

# # models.invoke("Provide me the details about the movie BAL GANESH")
# res=model_with_structure.invoke("Provide me the details about the movie Brahmastra")
# print(res)


# also prints raw message data with structured output data
# class Movie(BaseModel):
#     """A movie with details."""
#     title:str=Field(...,description="The title of the movie")
#     year:int=Field(...,description="This year the movie was released")
#     director:str=Field(...,description="The director of the movie")
#     ratings:float=Field(...,description="The movies ratings out of 10")

# model_with_structure=models.with_structured_output(Movie,include_raw=True)

# # models.invoke("Provide me the details about the movie BAL GANESH")
# res=model_with_structure.invoke("Provide me the details about the movie Brahmastra")
# print(res)


# class Actor(BaseModel):
#     name:str
#     role:str

# class MovieDetails(BaseModel):
#     title:str
#     year:int
#     cast:list[Actor]
#     genres:list[str]
#     budget:float | None=Field(None,description="Budget in millions USD")

# model_with_structure=models.with_structured_output(MovieDetails)

# res=model_with_structure.invoke("Provide details about the movie inception")
# print(res)


# Typed Dict
# from typing_extensions import TypedDict,Annotated
# class MovieDict(TypedDict):
#     """A movie with details."""
#     title:Annotated[str,...,"The title of the movie"]
#     year:Annotated[int,...,"This year the movie was released"]
#     director:Annotated[str,...,"The director of the movie"]
#     ratings:Annotated[float,...,"The movies ratings out of 10"]

# model_withtypedict=models.with_structured_output(MovieDict)
# res=model_withtypedict.invoke("Please provide the details of movie inception")
# # print(res)

# class Actor(TypedDict):
#     name:str
#     role:str

# class MovieDetails(TypedDict):
#     title:str
#     year:int
#     cast:list[Actor]
#     genres:list[str]
#     budget:float | None=Field(None,description="Budget in millions USD")

# model_with_structure=models.with_structured_output(MovieDetails)

# res=model_with_structure.invoke("Provide details about the movie mission impossible")
# print(res)



from dataclasses import dataclass
from langchain.agents import create_agent

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

@dataclass
class ContactInfo:
    """Contact information for a person."""
    name:str
    email:str
    phone:str

agent=create_agent(
    model=llm ,
    response_format=ContactInfo
)

result=agent.invoke({
    "messages":[{"role":"user","content":"Extract contact info from: John Doe, john@example.com, (555) 123-4567"}]
})

print(result["structured_response"])

