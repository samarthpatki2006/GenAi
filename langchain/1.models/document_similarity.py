from sentence_transformers import SentenceTransformer, util

documents=[
  "Machine learning enables computers to learn patterns from data and make predictions without being explicitly programmed.",
  "Deep learning uses artificial neural networks with multiple layers to extract complex features from large datasets.",
  "Natural Language Processing (NLP) allows machines to understand, interpret, and generate human language.",
  "Computer vision enables computers to analyze and interpret visual information from images and videos.",
  "Reinforcement learning trains intelligent agents to make decisions by interacting with an environment and receiving rewards or penalties."
]
model=SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings=model.encode(documents)
query="What is computer vision"
query_embedding=model.encode(query)

max_score=0
idx=0
for i in range(0,len(doc_embeddings)):
  score=util.cos_sim(doc_embeddings[i],query_embedding)
  print(score)
  if score>max_score:
    max_score=score
    idx=i

print(f"Document: {documents[idx]}, score: {max_score}")