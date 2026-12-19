from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# StrOutputParser: Extract the content from result, which can be then used to pass it on to next module in the chain

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=256)

template1=PromptTemplate(
  template="Write a detailed summary on the topic: {topic}",
  input_variables=["topic"]
)

template2=PromptTemplate(
  template="Write a detailed summary on the topic: {topic}",
  input_variables=["topic"]
)

# Without output parser
# prompt1=template1.invoke({"topic":"black hole"})
# result1=model.invoke(prompt1)
# prompt2=template2.invoke({"topic":result1.content});
# result2=model.invoke(prompt2)
# print(result2)



parser=StrOutputParser()
chain=template1 | model | parser | template2 |  model | parser# pyright: ignore[reportOperatorIssue]

res=chain.invoke({"topic":"black hole"})
print(res)



