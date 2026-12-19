from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from dotenv import load_dotenv 
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv() 
model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.5,max_tokens=256)

class Person(BaseModel):
  name:str =Field(description="Name of the person")
  location: str =Field(description="Location of the person")
  age: int =Field(description="Age of the person")

parser=PydanticOutputParser(pydantic_object=Person)

template=PromptTemplate(
  template="Give me a name of the person from the location: {location} \n {format_instruction}",
  input_variables=["location"],
  partial_variables={"format_instruction":parser.get_format_instructions()}
)

chain= template | model | parser
res=chain.invoke({"location":"London"})

print(res.name)

