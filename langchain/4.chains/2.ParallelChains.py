from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv 
from langchain_groq import ChatGroq 
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)

parser=StrOutputParser()

template1=PromptTemplate(
  template="Give me a detailed explanation on the topic: {topic}",
  input_variables=["topic"]
)

template2=PromptTemplate(
  template="Generate a quiz on the topic: {topic}",
  input_variables=["topic"]
)

template3=PromptTemplate(
  template="Merge the explanation and quiz into a single source: {notes} and {quiz}",
  input_variables=["notes","quiz"]
)

parallel_chain=RunnableParallel({
  "notes":template1 | model | parser,
  "quiz":template2 | model | parser
})

merge_chain=template3 | model | parser 

chain=parallel_chain | merge_chain 

text=""" Topic: Artificial Intelligence

"Artificial Intelligence (AI) is a branch of computer science that focuses on creating machines capable of performing tasks that typically require human intelligence. These tasks include learning, problem-solving, decision-making, speech recognition, and understanding natural language.

Machine Learning, a subset of AI, enables systems to learn patterns from data and improve their performance without being explicitly programmed. Deep Learning, a subset of Machine Learning, uses artificial neural networks with multiple layers to solve complex problems such as image recognition, speech processing, and autonomous driving.

AI is increasingly being used in healthcare, education, finance, transportation, and entertainment. However, it also raises concerns regarding data privacy, job displacement, bias, and ethical decision-making."
"""

res=chain.invoke({"topic":text})

print(res)


print(res)
