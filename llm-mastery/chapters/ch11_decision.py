"""Chapter 11 - Which path? Prompt, RAG, fine-tune, continued pretraining or from scratch.

What it teaches
  The "escalation ladder": go only as far up as the problem needs.
    1 prompt engineering      hours,  0 data
    2 RAG                     days,   your documents
    3 SFT / LoRA              weeks,  100s-1000s of examples, 1 GPU
    4 preference / RL tuning  weeks,  pairs or a checkable reward
    5 continued pretraining   months, billions of domain tokens, many GPUs
    6 pretrain from scratch   frontier labs: trillions of tokens, millions of GPU-hours
  Plus the closed-vs-open question: closed models (Claude Fable, GPT, Gemini Pro)
  never give you weights, so steps 3-6 need an OPEN-weight base model.

Run:  python3 -m chapters.ch11_decision                 (prints the demo scenarios)
      python3 -m chapters.ch11_decision --ask           (answer the questions yourself)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass
class Need:
    facts_change_or_private: bool = False   # prices, policies, tickets, your PDFs
    must_cite_sources: bool = False
    wrong_format_or_tone: bool = False       # model knows it, answers in the wrong shape
    narrow_skill: bool = False               # e.g. extract 30 fields from claim forms
    has_pairs_or_checker: bool = False       # preference pairs, unit tests, exact answers
    domain_language_unknown: bool = False    # model can't read the domain's jargon at all
    domain_tokens: float = 0                 # raw domain text you own (tokens)
    needs_own_weights: bool = False          # on-prem, air-gapped, custom serving
    base_model_is_closed: bool = True        # e.g. Claude Fable, GPT, Gemini Pro


def recommend(n: Need) -> list[str]:
    steps = ["1. Prompt engineering: system prompt, few-shot, structured output (always first)"]
    if n.facts_change_or_private or n.must_cite_sources:
        steps.append("2. RAG: retrieve your documents at question time; cite them")
    tune = n.wrong_format_or_tone or n.narrow_skill
    if tune:
        steps.append("3. SFT with LoRA/QLoRA on 500-5,000 clean examples")
    if n.has_pairs_or_checker:
        steps.append("4. DPO (preference pairs) or GRPO/RLVR (a program checks answers)")
    if n.domain_language_unknown and n.domain_tokens >= 1e8:
        steps.append("5. Continued pretraining on the domain corpus with 10-30% general replay")
    elif n.domain_language_unknown:
        steps.append("5. (skip CPT: under ~100M domain tokens it rarely pays off; use RAG + SFT)")
    weight_steps = tune or n.has_pairs_or_checker or n.domain_language_unknown or n.needs_own_weights
    if weight_steps and n.base_model_is_closed:
        steps.append("!  Your base model is closed-weight. You cannot train its weights.\n"
                     "   Option A: keep it and stop at prompts + RAG + tools.\n"
                     "   Option B: switch to an open-weight base (Qwen, Llama, DeepSeek, Mistral, "
                     "Gemma, gpt-oss; check the licence) and run steps 3-5 there.\n"
                     "   Do NOT train a competing model on a closed model's outputs: provider terms forbid it.")
    steps.append("6. Evaluate every step on a held-out set + a general regression suite")
    return steps


SCENARIOS = {
    "Chatbot over our 2,000 policy PDFs, answers must cite pages": Need(
        facts_change_or_private=True, must_cite_sources=True),
    "Take Claude Fable and 'make it advanced' with our claims data": Need(
        facts_change_or_private=True, narrow_skill=True, base_model_is_closed=True),
    "Extract 40 fields from scanned FNOL forms into JSON, on-prem": Need(
        narrow_skill=True, wrong_format_or_tone=True, needs_own_weights=True, base_model_is_closed=False),
    "Math tutor that must get answers right": Need(
        has_pairs_or_checker=True, narrow_skill=True, base_model_is_closed=False),
    "Model for a rare legal language, we own 20B tokens of text": Need(
        domain_language_unknown=True, domain_tokens=2e10, base_model_is_closed=False),
}


def ask() -> Need:
    def yn(q):
        return input(q + " [y/N] ").strip().lower().startswith("y")
    return Need(
        facts_change_or_private=yn("Do the facts change often or live in private documents?"),
        must_cite_sources=yn("Must answers cite sources?"),
        wrong_format_or_tone=yn("Does the model know the answer but reply in the wrong format/tone?"),
        narrow_skill=yn("Is it one narrow, repeated skill?"),
        has_pairs_or_checker=yn("Do you have preference pairs or a program that checks answers?"),
        domain_language_unknown=yn("Does the model fail to understand your domain's language?"),
        domain_tokens=float(input("How many tokens of raw domain text do you own? (e.g. 2e9) ") or 0),
        needs_own_weights=yn("Must the model run on your own servers?"),
        base_model_is_closed=yn("Is the model you want to improve closed-weight (Claude, GPT, Gemini)?"),
    )


def main():
    if "--ask" in sys.argv:
        for s in recommend(ask()):
            print(s)
        return
    for title, need in SCENARIOS.items():
        print("=" * 70)
        print("Scenario:", title)
        for s in recommend(need):
            print("  " + s.replace("\n", "\n  "))


if __name__ == "__main__":
    main()
