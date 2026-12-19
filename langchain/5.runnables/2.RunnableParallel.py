from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableSequence,RunnableParallel

from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv 
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.2,max_tokens=500)

parser=StrOutputParser()

template1=PromptTemplate(
  template="Generate a tweet about the topic: {topic}",
  input_variables=["topic"]
)

template2=PromptTemplate(
  template="Generate a linkedin post about the topic: {topic}",
  input_variables=["topic"]
)

parellel_chain=RunnableParallel({
  "tweet":RunnableSequence(template1,model,parser),
  "linkedin":RunnableSequence(template2,model,parser),
})

res=parellel_chain.invoke({"topic":"AI"})
print(res)