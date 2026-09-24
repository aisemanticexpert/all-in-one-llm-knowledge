# file: ch01_basics/bigram.py
import random
from collections import Counter, defaultdict

corpus = [
    "the cat sat on the mat",
    "the cat ate the fish",
    "the dog sat on the rug",
    "the dog chased the cat",
    "a cat is a small animal",
]

# 1. "Training": count which word follows which.
follows: dict[str, Counter] = defaultdict(Counter)
for sentence in corpus:
    words = ["<s>"] + sentence.split() + ["</s>"]  # start / end markers
    for current, nxt in zip(words, words[1:]):
        follows[current][nxt] += 1


def next_word_probs(word: str) -> dict[str, float]:
    """Turn raw counts into probabilities for the next word."""
    counts = follows[word]
    total = sum(counts.values())
    return {w: c / total for w, c in counts.items()}


def generate(max_words: int = 10, seed: int = 0) -> str:
    """Repeatedly sample the next word until we hit </s>."""
    rng = random.Random(seed)
    word, output = "<s>", []
    for _ in range(max_words):
        probs = next_word_probs(word)
        word = rng.choices(list(probs), weights=list(probs.values()))[0]
        if word == "</s>":
            break
        output.append(word)
    return " ".join(output)


print("After 'the':", {w: round(p, 2) for w, p in next_word_probs("the").items()})
print("After 'cat':", {w: round(p, 2) for w, p in next_word_probs("cat").items()})
for seed in range(6):
    print(f"seed {seed}:", generate(seed=seed))
