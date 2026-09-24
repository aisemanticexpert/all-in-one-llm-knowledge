# file: ch02_transformer/count_tokens.py
import tiktoken

enc = tiktoken.get_encoding("o200k_base")  # downloads the vocabulary once

for text in ["Hello, world!", "Tokenization is fun.", "The cat sat on the mat."]:
    ids = enc.encode(text)
    pieces = [enc.decode([i]) for i in ids]
    print(f"{len(ids):2d} tokens  {pieces}  ids={ids}")

print(enc.decode(enc.encode("Round trip works!")))
