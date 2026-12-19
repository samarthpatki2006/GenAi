from dotenv import load_dotenv
from typing import TypedDict,Annotated, Literal, Optional
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

class Review(BaseModel):
  key_themes: list[str] = Field(description="Give all the key themes discussed in the review in a list")

  summary:str =Field(description="A brief summary of the product")

  sentiment: Literal["positive","negative","neutral"] =Field(description="The sentiment expressed by the user (positive, negative, neutral)")
  
  pros:Optional[list[str]] =Field(default=None,description="Write down all the pros of the product in a list")

  pros:Optional[list[str]] =Field(default=None,description="Write down all the cons of the product in a list")
  
  name:Optional[str] =Field(default=None,description="Name of the author")

model=ChatGroq(model="openai/gpt-oss-120b",temperature=0,max_tokens=2048)

structured_model=model.with_structured_output(Review) # type: ignore[arg-type]

result=structured_model.invoke("""I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.
The S-Pen integration is a great touch for note-taking and quick sketches, though I don’t use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.
However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.
Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
Cons:
Bulky and heavy—not great for one-handed use
Bloatware still exists in One UI
Expensive compared to competitors
Authored By: Ravi Shekar """)

print(result.pros) # type: ignore
