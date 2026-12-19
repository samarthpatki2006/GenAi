# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate

# load_dotenv()


# llm = HuggingFaceEndpoint(
#     repo_id="HuggingFaceH4/zephyr-7b-beta",
#     task="text-generation",
#     max_new_tokens=512,
#     do_sample=False,
#     repetition_penalty=1.03,
#     provider="auto",  # let Hugging Face choose the best provider for you
# ) # type: ignore

# model = ChatHuggingFace(llm=llm)

# template=PromptTemplate(
#   template="Explain the topic: {topic} briefly",
#   input_variables=["topic"]
# )
# prompt=template.invoke({"topic":"NLP"})
# res=model.invoke(prompt)
# print(res)