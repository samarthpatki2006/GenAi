from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

embedding = HuggingFaceEmbeddings(
  model_name="sentence-transformers/all-MiniLM-L6-v2"
)

splitter = SemanticChunker(
  embeddings=embedding,
  breakpoint_threshold_type="standard_deviation",
  breakpoint_threshold_amount=1.0
)

text = """
Artificial Intelligence is transforming the modern world. Machine learning is a subset of artificial intelligence that enables computers to learn from data. Deep learning uses neural networks with multiple layers to solve complex problems. Large language models are trained on enormous amounts of text data to understand and generate human language.

The solar system consists of the Sun and all the celestial objects gravitationally bound to it. Earth is the third planet from the Sun and is the only known planet to support life. Jupiter is the largest planet in our solar system and has a massive atmosphere consisting primarily of hydrogen and helium.

Python is a popular programming language known for its simplicity and readability. It is widely used in web development, automation, data science, and artificial intelligence. Libraries like NumPy and Pandas make numerical computing and data manipulation easier. Django and Flask are commonly used frameworks for building web applications.

Cricket is one of the most popular sports in the world. It is played between two teams, each consisting of eleven players. The objective is to score more runs than the opposing team. Test cricket, One Day Internationals, and Twenty20 are the three major formats of international cricket.
"""

chunks=splitter.split_text(text)

print(chunks)