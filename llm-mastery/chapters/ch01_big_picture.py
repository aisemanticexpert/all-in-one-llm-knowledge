"""Chapter 1 - The big picture: one forward pass, every stage printed.

What it teaches
  text -> tokens -> token ids -> embedding vectors -> transformer layers
  -> logits (one score per vocabulary entry) -> softmax -> next token
and how a chat assistant is the same loop wrapped in a chat template.

The model here is tiny and UNTRAINED (random weights), so the predicted word
is nonsense. That is the point: the plumbing is identical to a 400B model,
only the sizes and the training differ. Chapter 7 trains one for real.

Run:  python -m chapters.ch01_big_picture
"""
from __future__ import annotations

import torch
import torch.nn as nn

torch.manual_seed(0)

# 1. A toy vocabulary (real models learn 128k-262k entries with BPE, ch02)
VOCAB = ["<eos>", "the", "claim", "is", "covered", "by", "policy", "not", "flood", "fire", "."]
STOI = {w: i for i, w in enumerate(VOCAB)}


def tokenize(text: str) -> list[str]:
    return text.lower().replace(".", " .").split()


class TinyLM(nn.Module):
    """Embedding -> N decoder layers (causal) -> unembedding."""

    def __init__(self, vocab: int, d_model: int = 16, n_layers: int = 2, n_heads: int = 2, max_len: int = 32):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)        # vocab x d_model lookup table
        self.pos_emb = nn.Embedding(max_len, d_model)      # learned positions (ch05 shows RoPE)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)  # d_model -> one score per token

    def forward(self, ids: torch.Tensor, verbose: bool = False) -> torch.Tensor:
        T = ids.shape[1]
        x = self.tok_emb(ids) + self.pos_emb(torch.arange(T))
        if verbose:
            print(f"  embeddings      {tuple(x.shape)}   (batch, tokens, d_model)")
        causal = nn.Transformer.generate_square_subsequent_mask(T)  # token i sees only <= i
        x = self.blocks(x, mask=causal, is_causal=True)
        if verbose:
            print(f"  after layers    {tuple(x.shape)}   same shape, now context-aware")
        logits = self.lm_head(self.norm(x))
        if verbose:
            print(f"  logits          {tuple(logits.shape)}   one score per vocab entry, per position")
        return logits


def chat_template(system: str, user: str) -> str:
    """How a chat turns into ONE string the model continues (format varies per model)."""
    return (f"<|system|>\n{system}<|end|>\n"
            f"<|user|>\n{user}<|end|>\n"
            f"<|assistant|>\n")


def main() -> None:
    text = "the claim is covered by"
    toks = tokenize(text)
    ids = torch.tensor([[STOI[t] for t in toks]])
    print("1. text         :", repr(text))
    print("2. tokens       :", toks)
    print("3. token ids    :", ids.tolist()[0])

    model = TinyLM(len(VOCAB)).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"4. model        : {n_params:,} parameters (a frontier model has ~10^11-10^12)")
    with torch.no_grad():
        logits = model(ids, verbose=True)

    last = logits[0, -1]                          # only the LAST position predicts the next token
    probs = torch.softmax(last, dim=-1)
    top = torch.topk(probs, 3)
    print("5. next-token probabilities (untrained, so random):")
    for p, i in zip(top.values, top.indices):
        print(f"     {VOCAB[i]:>8s}  {p.item():.3f}")
    print("6. generation   : append the chosen token, run again, repeat until <eos>")

    print("\n7. a chat assistant is the same loop. The chat is flattened first:")
    print(chat_template("You are a helpful insurance assistant.", "Is flood covered?"))
    print("   ...and the model keeps predicting the next token after '<|assistant|>'.")


if __name__ == "__main__":
    main()
