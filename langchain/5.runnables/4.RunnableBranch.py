from dotenv import load_dotenv 
from langchain_core.runnables import RunnableBranch,RunnableSequence,RunnableParallel,RunnablePassthrough 
from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser

load_dotenv() 

def count_words(str):
  return len(str.split())

model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.2,max_tokens=500)

prompt1=PromptTemplate(
  template="Write a detailed report on the topic: {topic}",
  input_variables=["topic"]
)
prompt2=PromptTemplate(
  template="Summarize the report: {report}",
  input_variables=["report"]
)
parser=StrOutputParser()

report_gen_chain=RunnableSequence(prompt1,model,parser)
cond_chain=RunnableBranch(
  (lambda x:len(x.split())>50, RunnableSequence(prompt2,model,parser)), # type: ignore
  RunnablePassthrough(),
)

chain=RunnableSequence(report_gen_chain,cond_chain)

res=chain.invoke({"topic":"NLP"})

print(res)

