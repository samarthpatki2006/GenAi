from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser # type: ignore
config={
    "run_name":"test",
    "tags":["llm app","report-generation"],
    "metadata":{
      "model":"openai/gpt-oss-120b",
      "temperature":0,
      "parser":"str output parser"
    }
}
result = chain.invoke({'topic': 'Unemployment in India'},config=config)

print(result)
