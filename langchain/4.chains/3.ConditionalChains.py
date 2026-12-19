from dotenv import load_dotenv 
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import PydanticOutputParser ,StrOutputParser
from typing import Literal 
from pydantic import BaseModel, Field 
from langchain_core.runnables import RunnableBranch,RunnableLambda

load_dotenv()

class Review(BaseModel):
  sentiment:Literal["positive","negative"] =Field(description="Give the sentiment of user on the product")

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=256)


parser=PydanticOutputParser(pydantic_object=Review)
str_parser=StrOutputParser()


template1=PromptTemplate(
  template="Classify the user review into one of the two categories. Review: {review}, {format_instruction}",
  input_variables=["review"],
  partial_variables={"format_instruction":parser.get_format_instructions()}
)
template2=PromptTemplate(
  template="Write a  response for the positive review. Review: {review}, ",
  input_variables=["review"],
)
template3=PromptTemplate(
  template="Write a response for the negative review. Review: {review}, ",
  input_variables=["review"],
)


review="This is a terrible product, Please sack your CEO"

classifier_chain=template1 | model | parser 
branch_chain=RunnableBranch(
  (lambda x:x.sentiment=="positive", template2 | model | str_parser), # type: ignore
  (lambda x:x.sentiment=="negative", template3 | model | str_parser), # type: ignore
  RunnableLambda(lambda x: "Could not find sentiment")
)


chain=classifier_chain | branch_chain

res=chain.invoke({"review":review})

print(res)
