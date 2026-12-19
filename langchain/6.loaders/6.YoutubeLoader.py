from langchain_community.document_loaders import YoutubeLoader

loader = YoutubeLoader.from_youtube_url(
  "https://www.youtube.com/watch?v=b3rI9rCKaU0",
  add_video_info=False,
  language=["en"],
)

docs = loader.load()
print(docs)
