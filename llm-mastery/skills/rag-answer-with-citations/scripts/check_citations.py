"""Check that every sentence ends with a citation to a retrieved id."""
import json
import re
import sys


def check(answer: str, allowed: set[str]) -> dict:
    sents = [s for s in re.split(r"(?<=[.!?\]])\s+", answer.strip()) if s]
    uncited = [s for s in sents if not re.search(r"\[[\w-]+\][.!?]?\s*$", s)]
    used = set(re.findall(r"\[([\w-]+)\]", answer))
    return {"ok": not uncited and used <= allowed, "uncited": uncited,
            "unknown_ids": sorted(used - allowed)}


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1], set(sys.argv[2].split(",")))))
