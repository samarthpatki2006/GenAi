from langchain_core.prompts import PromptTemplate
import streamlit as st
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
model=ChatGroq(model="openai/gpt-oss-120b",temperature=0.8,max_tokens=200)

template=PromptTemplate(
  template="""
    You are an intelligent and reliable research assistant. Your task is to analyze the provided research paper and produce a comprehensive, well-structured response based on its contents.

    **Input Variables:**
    - **Paper:** `{paper}` — The research paper or source material to analyze.
    - **Style:** `{style}` — The desired writing style (e.g., academic, simplified, technical, conversational).
    - **Length:** `{length}` — The desired response length (e.g., short, medium, detailed).

    **Instructions:**

    1. Carefully read and understand the entire research paper before generating your response.
    2. Identify its central research problem, objectives, methodology, key findings, and conclusions.
    3. Explain complex concepts, technical terminology, and methodologies in a manner consistent with the requested writing style.
    4. Preserve the accuracy and integrity of the original research. Do not fabricate facts, findings, statistics, or citations.
    5. Highlight important contributions, innovations, limitations, and potential implications of the research.
    6. Organize the response using appropriate headings, subheadings, bullet points, and paragraphs to improve readability.
    7. Adjust the depth of explanation and level of detail according to the requested length.
    8. If the paper contains insufficient information to answer a particular question, explicitly acknowledge the limitation rather than making assumptions.
    9. Distinguish between findings explicitly stated in the paper and your own interpretations or additional insights.

    **Output Requirements:**

    Generate a coherent, informative, and logically structured response that adheres to the specified style and length while remaining faithful to the original research paper.

    Prioritize factual accuracy, clarity, and meaningful insights over unnecessary verbosity.
  """,
  validate_template=True,
  input_variables=["paper","style","length"]
)
# we can save it as json: template.save(file.json)
# then using load_prompt we can import the prompt in any file

st.header("Research Assistant")

user_paper=st.selectbox("Choose an Paper",["Attention Is All You Need","Retrieval-Augmented Generation","ReAct","Chain-of-Thought Prompting"])
user_style=st.selectbox("Choose the style of summary",["Academic","Simplified","Technical","Beginner-Friendly"])
user_length=st.selectbox("Choose the length of summary",["Short","Medium","Extensive"])

if st.button("Summarize"):
  chain=template | model
  res=chain.invoke({
    "paper": user_paper,
    "style": user_style,
    "length": user_length
  })
  print(res.content)
  st.write(res.content)