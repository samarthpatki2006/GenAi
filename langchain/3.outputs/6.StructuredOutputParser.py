from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
load_dotenv()

model=ChatGroq(model="openai/gpt-oss-120b",temperature=1.5,max_tokens=256)

schema=[
  ResponseSchema(name="fact1",description="Fact 1 about the topic"),
  ResponseSchema(name="fact1",description="Fact 2 about the topic"),
  ResponseSchema(name="fact1",description="Fact 3 about the topic")
]
parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(
  template="Facts on the topic: {topic} \n{format_instruction}",
  input_variables=["topic"],
  partial_variables={"format_instruction":parser.get_format_instructions()}
)

chain=template | model |parser
res=chain.invoke({"topic":"Langchain Runnnables"})

print(res)
