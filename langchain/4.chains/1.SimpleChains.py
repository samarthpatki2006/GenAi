from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv 
from langchain_groq import ChatGroq 
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)

parser=StrOutputParser()

template1=PromptTemplate(
  template="Give me a detailed explanation on the topic: {topic}",
  input_variables=["topic"]
)

template2=PromptTemplate(
  template="Give me a brief summary in 5 points from the detailed report: {report}",
  input_variables=["report"]
)

chain=template1 | model | parser | template2 | model | parser # type: ignore
res=chain.invoke({"topic":"Kerberos Algorithm"})

print(res)
