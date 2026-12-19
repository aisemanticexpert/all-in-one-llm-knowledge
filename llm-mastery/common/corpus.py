"""Small offline corpora so every chapter runs without downloads.

* load_training_text(): ~1 MB of real English taken from the docstrings of the
  Python standard library (PSF licence). Good enough to watch a tiny GPT learn.
* DOCS: a mini knowledge base (insurance + LLM basics) used by RAG, GraphRAG,
  rerankers, agents and evaluation chapters.
"""
from __future__ import annotations

import importlib
import pkgutil
import re

_STDLIB = ["json", "re", "os", "pathlib", "collections", "itertools", "functools", "datetime",
           "decimal", "fractions", "statistics", "random", "string", "textwrap", "argparse",
           "logging", "unittest", "doctest", "csv", "sqlite3", "email", "http", "urllib",
           "asyncio", "threading", "multiprocessing", "subprocess", "shutil", "tempfile",
           "inspect", "typing", "dataclasses", "enum", "heapq", "bisect", "array", "struct",
           "pickle", "copy", "pprint", "difflib", "zipfile", "tarfile", "gzip", "hashlib",
           "hmac", "secrets", "uuid", "socket", "ssl", "selectors", "xml", "html", "calendar",
           "locale", "gettext", "codecs", "io", "contextlib", "abc", "numbers", "math", "cmath",
           "operator", "weakref", "types", "traceback", "warnings", "timeit", "trace", "pdb"]


def load_training_text(max_chars: int = 1_000_000) -> str:
    seen, chunks = set(), []

    def add(doc):
        if isinstance(doc, str) and len(doc) > 80:
            d = re.sub(r"[ \t]+", " ", doc.strip())
            if d not in seen:
                seen.add(d)
                chunks.append(d)

    for name in _STDLIB:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        add(mod.__doc__)
        for attr in dir(mod):
            obj = getattr(mod, attr, None)
            add(getattr(obj, "__doc__", None))
            for sub in dir(obj)[:60] if isinstance(obj, type) else []:
                add(getattr(getattr(obj, sub, None), "__doc__", None))
        if sum(map(len, chunks)) > max_chars:
            break
    text = "\n\n".join(chunks)
    return text[:max_chars]


DOCS = [
    {"id": "pol-001", "title": "Homeowners policy HO-3 overview",
     "text": "A homeowners HO-3 policy covers the dwelling (Coverage A) on an open-perils basis. "
             "Personal property (Coverage C) is covered for named perils only. Flood and earthquake "
             "are excluded and need separate policies. The standard deductible is 1,000 dollars per occurrence."},
    {"id": "pol-002", "title": "Hurricane deductible",
     "text": "In coastal states a hurricane deductible applies instead of the standard deductible. "
             "It is usually 2 percent of the Coverage A dwelling limit. For a 400,000 dollar dwelling "
             "limit the hurricane deductible is 8,000 dollars."},
    {"id": "pol-003", "title": "Personal auto split limits",
     "text": "Personal auto liability limits written as 100/300/100 mean 100,000 dollars bodily injury "
             "per person, 300,000 dollars bodily injury per accident and 100,000 dollars property damage per accident."},
    {"id": "clm-001", "title": "First notice of loss",
     "text": "First notice of loss (FNOL) is the first report of a claim to the insurer. The adjuster then "
             "verifies that the policy was in force on the date of loss and that the peril is covered."},
    {"id": "clm-002", "title": "Claim reserves",
     "text": "A case reserve is the money set aside for a known claim. Incurred loss equals paid loss plus "
             "outstanding reserve. Reserves are adjusted as more facts about the claim arrive."},
    {"id": "clm-003", "title": "Subrogation",
     "text": "Subrogation lets the insurer recover what it paid from the party at fault, for example a "
             "manufacturer whose faulty appliance caused a kitchen fire."},
    {"id": "llm-001", "title": "Tokens",
     "text": "Large language models read text as tokens. A tokenizer such as byte-pair encoding splits "
             "words into frequent sub-word pieces and maps each piece to an integer id."},
    {"id": "llm-002", "title": "Embeddings",
     "text": "An embedding is a list of numbers that places a piece of text in a vector space so that "
             "texts with similar meaning end up close together. Common sizes are 384, 768, 1024 and 3072 dimensions."},
    {"id": "llm-003", "title": "Retrieval augmented generation",
     "text": "Retrieval augmented generation (RAG) retrieves relevant passages from a knowledge base and "
             "puts them into the prompt so the model answers from evidence instead of memory."},
    {"id": "llm-004", "title": "Context window",
     "text": "The context window is the maximum number of tokens the model can attend to at once. It is "
             "fixed by training sequence length and positional encoding, and limited by memory for the KV cache."},
    {"id": "llm-005", "title": "Hallucination",
     "text": "A hallucination is fluent output that is not supported by facts. Grounding answers in "
             "retrieved sources, asking for citations and allowing the model to say I don't know reduce it."},
    {"id": "llm-006", "title": "Fine-tuning",
     "text": "Fine-tuning continues training a pretrained model on a smaller task dataset. LoRA trains small "
             "low-rank adapter matrices instead of all weights, which cuts GPU memory by a large factor."},
]

QA = [  # small golden set for evaluation chapters
    {"q": "What is the hurricane deductible for a 400,000 dollar dwelling limit?", "a": "8,000 dollars", "doc": "pol-002"},
    {"q": "Does an HO-3 policy cover flood?", "a": "No, flood is excluded", "doc": "pol-001"},
    {"q": "What does 100/300/100 mean in auto insurance?", "a": "100k per person, 300k per accident bodily injury, 100k property damage", "doc": "pol-003"},
    {"q": "How is incurred loss calculated?", "a": "paid loss plus outstanding reserve", "doc": "clm-002"},
    {"q": "What does LoRA train?", "a": "small low-rank adapter matrices", "doc": "llm-006"},
]


if __name__ == "__main__":
    t = load_training_text()
    print(len(t), "chars of training text")
    print(len(DOCS), "docs,", len(QA), "golden QA pairs")
