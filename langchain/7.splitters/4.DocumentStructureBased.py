from langchain_text_splitters import RecursiveCharacterTextSplitter, Language 

text="""from dataclasses import dataclass, field
from typing import List

@dataclass
class Item:
    name: str
    price: float
    quantity: int = 1

@dataclass
class Order:
    order_id: str
    items: List[Item] = field(default_factory=list)

    def add_item(self, item: Item) -> None:
        self.items.append(item)

    def subtotal(self) -> float:
        return sum(item.price * item.quantity for item in self.items)
"""

splitter=RecursiveCharacterTextSplitter.from_language(
  language=Language.PYTHON,
  chunk_size=200,
  chunk_overlap=40
)

chunks=splitter.split_text(text)

print(chunks)