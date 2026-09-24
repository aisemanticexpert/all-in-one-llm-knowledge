# file: ch06_rag/fake_embed.py
import re
import zlib

import numpy as np


def fake_embed(texts: list[str], dims: int = 256) -> list[list[float]]:
    """Offline stand-in for embed(): hashed bag of words. Keyword-level only!"""
    vectors = np.zeros((len(texts), dims), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            vectors[row, zlib.crc32(word.encode()) % dims] += 1.0
    return vectors.tolist()
