from dotenv import load_dotenv
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.8, max_tokens=200)

examples = [
    {
        "input": "I was charged twice for my subscription this month.",
        "output": "Billing Issue",
    },
    {
        "input": "The app crashes every time I try to log in.",
        "output": "Technical Problem",
    },
    {
        "input": "Can you explain how to upgrade my plan?",
        "output": "General Inquiry",
    },
    {
        "input": "I need a refund for a payment I didn't authorize.",
        "output": "Billing Issue",
    },
]


few_shot_template = FewShotPromptTemplate(
    examples=examples,
    example_prompt=PromptTemplate(
        input_variables=["input", "output"], template="Ticket: {input}, Category: {output}"
    ),
    prefix=(
        "Classify the following customer support tickets into one of the"
        " categories: Billing Issue, Technical Problem, or General"
        " Inquiry.\n\n"
    ),
    suffix="\nTicket: {user_input}\nCategory:",
    input_variables=["user_input"],
)

prompt = few_shot_template.invoke({"user_input": "App crashes every time"})
res = model.invoke(prompt)

print(res.content)
