# file: smoke_test.py
from llm import chat, embed, MODEL

print("Model:", MODEL)
print(chat("Say hello to a new graduate in one short sentence."))
print("Embedding length:", len(embed(["hello"])[0]))
