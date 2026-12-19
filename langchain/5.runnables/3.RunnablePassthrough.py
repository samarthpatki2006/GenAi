from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv 
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.2,max_tokens=500)

parser=StrOutputParser()

template1=PromptTemplate(
  template="Crack a very small (30-50 words) joke on the topic: {topic}",
  input_variables=["topic"]
)

template2=PromptTemplate(
  template="Explain me the joke: {joke}",
  input_variables=["joke"]
)
sequence_chain=RunnableSequence(template1,model,parser)

parallel_chain=RunnableParallel({
  "joke":RunnablePassthrough(),
  "explanation":RunnableSequence(template2,model,parser)
})

chain=RunnableSequence(sequence_chain,parallel_chain)
res=chain.invoke({"topic":"AI"})
print(res)