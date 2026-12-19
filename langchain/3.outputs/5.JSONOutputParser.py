from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
load_dotenv()
# JSONOutput parser doesnt control the fields that will appear in the output
model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.5,max_tokens=256)

parser=JsonOutputParser()

template=PromptTemplate(
  template="Facts on the topic: {topic} \n {format_instruction}",
  input_variables=["topic"],
  partial_variables={"format_instruction":parser.get_format_instructions()}
)

chain=template | model | parser

res=chain.invoke({"topic":"Loop Engineering"})
print(res)