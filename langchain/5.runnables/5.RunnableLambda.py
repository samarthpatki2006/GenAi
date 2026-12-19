from dotenv import load_dotenv 
from langchain_core.runnables import RunnableLambda,RunnableSequence,RunnableParallel,RunnablePassthrough 
from langchain_groq import ChatGroq 
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser

load_dotenv() 

def count_words(str):
  return len(str.split())

model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.2,max_tokens=500)

prompt=PromptTemplate(
  template="Write a small joke on the topic: {topic}",
  input_variables=["topic"]
)
parser=StrOutputParser()

joke_gen_chain=RunnableSequence(prompt,model,parser)
parallel_chain=RunnableParallel({
  "joke":RunnablePassthrough(),
  "word_count":RunnableLambda(count_words)
})
chain=RunnableSequence(joke_gen_chain,parallel_chain)
res=chain.invoke({"topic":"NLP"})

print(res)