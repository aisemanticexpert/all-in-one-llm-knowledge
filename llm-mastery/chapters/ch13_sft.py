"""Chapter 13 - Supervised fine-tuning (SFT), chat templates and assistant-only loss.

What it teaches
  1. A chat template turns a list of messages into ONE token string with special
     markers. We use a ChatML-style template (Qwen uses the same idea):
        <|im_start|>system\\n...<|im_end|>\\n<|im_start|>user\\n...<|im_end|>\\n
        <|im_start|>assistant\\n...<|im_end|>\\n
  2. Labels = input ids, but every token that is NOT written by the assistant gets
     label -100, so the loss only teaches the model how to ANSWER, not how to ask.
  3. A tiny model learns the answer format (and to stop at <|im_end|>) from a
     few dozen examples: SFT mostly teaches behaviour and format (the LIMA lesson).
  4. The same job with Hugging Face TRL's SFTTrainer (prompt/completion data
     -> loss on the completion only).

Real use: Qwen/Qwen3-0.6B or Llama-3.2-1B + tokenizer.apply_chat_template(...).

Run:  python3 -m chapters.ch13_sft        (FAST=1 for a shorter run)
"""
from __future__ import annotations

import os
import random

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # everything here is local
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GPT2Config, GPT2LMHeadModel

from common.corpus import load_training_text

FAST = bool(os.environ.get("FAST"))
torch.set_num_threads(1)
torch.manual_seed(0)
random.seed(0)
SPECIAL = ["<|pad|>", "<|im_start|>", "<|im_end|>"]
IGNORE = -100            # PyTorch cross-entropy skips this label

SYSTEM = "You are a claims assistant. Answer in one short sentence."
FACTS = [  # (question, answer) pairs: our tiny instruction dataset
    ("What does FNOL mean?", "FNOL means first notice of loss."),
    ("What is a case reserve?", "A case reserve is money set aside for a known claim."),
    ("How is incurred loss calculated?", "Incurred loss is paid loss plus outstanding reserve."),
    ("Is flood covered by an HO-3 policy?", "No, flood is excluded from an HO-3 policy."),
    ("What is subrogation?", "Subrogation recovers paid money from the party at fault."),
    ("What is a hurricane deductible?", "It is usually 2 percent of the dwelling limit."),
    ("What does 100/300/100 mean?", "100k per person, 300k per accident, 100k property damage."),
    ("What does Coverage A cover?", "Coverage A covers the dwelling."),
]


def render_chat(messages: list[dict], add_generation_prompt: bool = False) -> str:
    """Our chat template. HF stores the same logic as a Jinja string in tokenizer_config.json."""
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    if add_generation_prompt:
        out += "<|im_start|>assistant\n"
    return out


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = load_training_text(200_000) + " ".join(q + " " + a for q, a in FACTS) * 5
    tok.train_from_iterator([text], trainers.BpeTrainer(
        vocab_size=1200, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def encode_with_mask(tok: Tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Tokenise message by message so we know which tokens the assistant wrote."""
    ids, labels = [], []
    for m in messages:
        head = tok.encode(f"<|im_start|>{m['role']}\n").ids
        body = tok.encode(f"{m['content']}<|im_end|>\n").ids
        ids += head + body
        train_on = m["role"] == "assistant"
        labels += [IGNORE] * len(head) + (body if train_on else [IGNORE] * len(body))
    return ids, labels


def show_mask(tok: Tokenizer, ids: list[int], labels: list[int]):
    pieces = []
    for i, l in zip(ids, labels):
        t = tok.id_to_token(i) if tok.id_to_token(i) in SPECIAL else tok.decode([i])
        t = t.replace("\n", "\\n")
        pieces.append(f"[{t}]" if l != IGNORE else t)
    print("".join(pieces))
    print(f"-> {sum(l != IGNORE for l in labels)} of {len(ids)} tokens carry loss ([brackets])")


def make_batch(rows, pad_id):
    n = max(len(r[0]) for r in rows)
    x = torch.full((len(rows), n), pad_id)
    y = torch.full((len(rows), n), IGNORE)
    for i, (ids, lab) in enumerate(rows):
        x[i, :len(ids)] = torch.tensor(ids)
        y[i, :len(lab)] = torch.tensor(lab)
    return x, y


@torch.no_grad()
def answer(model, tok, question: str, max_new: int = 24) -> str:
    prompt = render_chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}], True)
    ids = tok.encode(prompt).ids
    end = tok.token_to_id("<|im_end|>")
    model.eval()
    for _ in range(max_new):
        nxt = int(model(torch.tensor([ids[-120:]])).logits[0, -1].argmax())
        if nxt == end:
            break
        ids.append(nxt)
    model.train()
    return tok.decode(ids[len(tok.encode(prompt).ids):]).strip()


def trl_sft_demo(model, tok: Tokenizer):
    """Same idea with TRL. Prompt/completion data => loss on the completion only."""
    try:
        from datasets import Dataset
        from transformers import PreTrainedTokenizerFast
        from trl import SFTConfig, SFTTrainer
        hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<|pad|>", eos_token="<|im_end|>")
        rows = [{"prompt": render_chat([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": q}], True),
                 "completion": a + "<|im_end|>"} for q, a in FACTS]
        cfg = SFTConfig(output_dir="/tmp/sft_demo", max_steps=4, per_device_train_batch_size=4,
                        learning_rate=1e-3, logging_steps=1, report_to=[], save_strategy="no",
                        use_cpu=True, completion_only_loss=True)
        trainer = SFTTrainer(model=model, args=cfg, train_dataset=Dataset.from_list(rows),
                             processing_class=hf_tok)
        out = trainer.train()
        print(f"TRL SFTTrainer ran {out.global_step} steps, final loss {out.training_loss:.3f}")
    except Exception as e:                       # keeps the chapter runnable on any TRL version
        print("TRL demo skipped:", type(e).__name__, str(e)[:160])


def main():
    tok = build_tokenizer()
    pad = tok.token_to_id("<|pad|>")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": FACTS[0][0]},
            {"role": "assistant", "content": FACTS[0][1]}]
    print("== 1. Rendered chat template ==")
    print(render_chat(msgs))
    print("== 2. Which tokens are trained (assistant only) ==")
    show_mask(tok, *encode_with_mask(tok, msgs))

    cfg = GPT2Config(vocab_size=tok.get_vocab_size(), n_positions=128, n_embd=64, n_layer=2, n_head=2,
                     bos_token_id=pad, eos_token_id=tok.token_to_id("<|im_end|>"), pad_token_id=pad)
    model = GPT2LMHeadModel(cfg)
    rows = [encode_with_mask(tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q},
                                   {"role": "assistant", "content": a}]) for q, a in FACTS]
    print("\n== 3. Before SFT ==")
    print("Q:", FACTS[3][0], "\nA:", answer(model, tok, FACTS[3][0]))

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    steps = 150 if FAST else 300
    for s in range(steps):
        x, y = make_batch(random.sample(rows, 4), pad)
        loss = model(x, labels=y).loss          # -100 labels are ignored inside
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 50 == 0 or s == steps - 1:
            print(f"step {s:3d} loss {loss.item():.3f}")
    print("\n== 4. After SFT: answers in the trained format and stops at <|im_end|> ==")
    print("   (a 0.2M-param model memorises these 8 pairs; a real model generalises the format)")
    for q, _ in FACTS[2:5]:
        print("Q:", q, "\nA:", answer(model, tok, q))

    print("\n== 5. The same with TRL SFTTrainer ==")
    trl_sft_demo(model, tok)


if __name__ == "__main__":
    main()
