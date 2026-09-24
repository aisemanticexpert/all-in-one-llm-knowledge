# file: ch06_rag/mini_rag.py
from llm import chat, embed
from policies import POLICIES
from vector_store import VectorStore

PROMPT = """You are an HR assistant. Answer the question using ONLY the
context between the <context> tags. If the answer is not in the context,
reply exactly: "I don't know based on the company policies."
Cite the policy id in square brackets, e.g. [policy-2].

<context>
{context}
</context>

Question: {question}"""

store = VectorStore()
store.add(POLICIES, embed(POLICIES),
          [{"id": f"policy-{i}"} for i in range(len(POLICIES))])


def answer(question: str, k: int = 2) -> str:
    hits = store.search(embed([question])[0], k=k)          # retrieve
    context = "\n\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    return chat(PROMPT.format(context=context, question=question))  # generate


if __name__ == "__main__":
    for q in ["How much vacation do I get?",
              "I lost my laptop at the airport. What should I do?",
              "What is the parental leave policy?"]:
        print("Q:", q)
        print("A:", answer(q), "\n")
