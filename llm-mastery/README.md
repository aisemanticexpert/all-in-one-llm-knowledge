# How LLMs Are Built, Trained, Made Advanced & Turned into Agents

Companion code for the handwritten study notes by **Rajesh Kumar Gupta**
(42 chapters, 76 pages, fresher to FAANG-interview level, current to December 2026).

Every chapter in the notes has a file here. Each file prints what it is doing, step by
step, so you can watch the idea work instead of taking it on trust. Change a number,
run it again, and see what moves.

## Run it

```bash
git clone https://github.com/aisemanticexpert/all-in-one-llm-knowledge
cd all-in-one-llm-knowledge
git checkout llm-mastery-handbook
cd llm-mastery
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m chapters.ch02_bpe_tokenizer     # any chapter, by module name
FAST=1 python -m chapters.ch07_tiny_gpt   # FAST=1 = shorter training runs
pytest -q                                 # runs every chapter as a test
```

Everything runs **offline on a laptop CPU**. No GPU, API key or model download is needed:

| Piece | Offline default (used in the notes) | Real thing on your machine |
|---|---|---|
| LLM | `MockLLM`: rule-based, deterministic, shows the plumbing | `LLM_PROVIDER=ollama LLM_MODEL=llama3.2` (free, local) or `openai` / `anthropic` / `openai_compat` with `LLM_MODEL=<current model id>` |
| Embeddings | `HashEmbedder`: hashed words + char-grams, 384 dims | `EMBED_MODEL=BAAI/bge-small-en-v1.5` (384 d) or `Qwen/Qwen3-Embedding-0.6B` (1024 d) |
| Models to train | tiny GPTs built from a config, trained for seconds | swap the config for an open-weight checkpoint, e.g. `Qwen/Qwen3-0.6B` |
| Training text | ~650k characters of Python stdlib docstrings | your own corpus |

The mock LLM is not intelligent. It exists so you can run and inspect prompts, tool calls,
agents, RAG and gateways without paying for tokens. Point the same code at a real model
when you want real answers.

## Chapters

| Ch | Notes pages | File | What you will see |
|---|---|---|---|
| 1 | 3 | `ch01_big_picture.py` | one forward pass, every stage printed: text, tokens, vectors, logits, next token |
| 2 | 4-5 | `ch02_bpe_tokenizer.py` | BPE merges by hand, then a real byte-level BPE trained on the corpus |
| 3 | 6-7 | `ch03_embeddings.py` | what a 384/1024/3072-d vector is, cosine, Matryoshka truncation, storage cost |
| 4 | 8-10 | `ch04_attention_numpy.py`, `ch04_transformer_block.py` | attention you can check by hand; a Llama-style block with shapes |
| 5 | 11-12 | `ch05_rope_context.py` | RoPE, position interpolation, NTK scaling, KV-cache memory for real configs |
| 6 | 13 | `ch06_sampling.py` | softmax, loss, perplexity, temperature / top-k / top-p |
| 7 | 14-16 | `ch07_tiny_gpt.py` | a GPT trained from zero on CPU, loss falling, text generated |
| 8 | 17 | `ch08_data_pipeline.py` | cleaning, MinHash dedup, quality filters, packing |
| 9 | 18-19 | `ch09_scaling_calc.py` | Chinchilla budget, 6ND FLOPs, training memory, GPU time and cost |
| 10 | 20 | `ch10_moe.py` | mixture-of-experts layer with top-k router and load-balancing loss |
| 11 | 21-22 | `ch11_decision.py` | prompt vs RAG vs fine-tune vs continued pretraining vs scratch |
| 12 | 23 | `ch12_continued_pretraining.py` | domain adaptation with replay to avoid forgetting |
| 13 | 24-25 | `ch13_sft.py` | chat templates and assistant-only loss masking |
| 14 | 26-27 | `ch14_lora.py` | LoRA from scratch, then PEFT, merge and unload |
| 15 | 28-29 | `ch15_reward_dpo.py` | Bradley-Terry reward model and DPO loss by hand |
| 16 | 30-31 | `ch16_grpo.py` | GRPO with a verifiable reward, plus self-consistency voting |
| 17 | 32 | `ch17_distillation.py` | a teacher model training a student |
| 18 | 33-34 | `ch18_self_learning.py` | generate, judge, filter, train, eval gate, rollback |
| 19 | 35 | `ch19_eval_harness.py` | exact match, F1, pass@k, judge with position swap, contamination check |
| 21 | 37-38 | `ch21_query_trace.py` | a user query traced through prefill, KV cache, decode and streaming |
| 22 | 39-40 | `ch22_inference_opt.py` | int8 quantization, KV-cache speed-up, speculative decoding |
| 23 | 41-42 | `ch23_llm_gateway.py` | an OpenAI-compatible gateway: routing, fallback, rate limits, cache, PII redaction |
| 24 | 43-44 | `ch24_prompting.py` | few-shot, JSON-schema output with retry, tool calling |
| 25 | 45 | `ch25_prompt_library.py`, `prompts/*.yaml` | versioned prompts with labels and an A/B eval |
| 26 | 46-47 | `ch26_minimal_rag.py` | RAG with every stage printed so you can see retrieval happen |
| 27 | 48-49 | `ch27_hybrid_search.py` | chunking, BM25, dense search, Reciprocal Rank Fusion |
| 28 | 50-51 | `ch28_rerank.py` | multi-query, HyDE and reranking, before and after |
| 29 | 52-53 | `ch29_hallucination_guard.py` | citation check, abstention, self-consistency, Chain-of-Verification |
| 30 | 54 | `ch30_rag_eval.py` | recall@k, MRR, nDCG, faithfulness, context precision |
| 31 | 55-56 | `ch31_ontology_kg.py` | a small OWL ontology in rdflib, SPARQL, shape checks |
| 32 | 57-59 | `ch32_graphrag.py` | ontology-constrained extraction, entity resolution, communities, local and global search |
| 33 | 60-61 | `ch33_agent_loop.py` | a ReAct agent loop with tools, memory and stop conditions |
| 34 | 62 | `ch34_intent_classifier.py` | rules, embedding kNN with threshold, logistic regression, LLM fallback |
| 35 | 63-65 | `ch35_multi_agent.py` | coordinator, clarification agent, parallel workers, coworker reviewer, citations |
| 36 | 66-67 | `ch36_skills.py`, `skills/*/SKILL.md` | how skills are discovered, chosen and loaded |
| 37 | 68-69 | `ch37_mcp_server.py`, `ch37_mcp_client.py` | an MCP server and a client talking over stdio |
| 38 | 70 | `ch38_guardrails.py` | injection screening, tool allowlists, approval gates, output redaction |
| 39 | 71-72 | `ch39_app.py` | the whole stack in one small app |
| 40 | 73 | `ch40_model_factory.py` | a model training another model, end to end, with an eval gate |

Chapters 20, 41 and 42 (why new models keep arriving, interview prep, cheat sheet) have no code.

## Layout

```
common/      llm.py (one client for mock / OpenAI / Anthropic / Ollama / any OpenAI-compatible server)
             embeddings.py (offline hash embedder or sentence-transformers)
             corpus.py (training text, mini knowledge base, golden Q&A)
chapters/    one runnable file per chapter
prompts/     versioned prompt templates (chapter 25)
skills/      two example Agent Skills (chapter 36)
tests/       runs every chapter
```

## A few facts that date quickly (checked December 2026)

- Closed models such as Claude Fable cannot be downloaded or continue-trained. To make a model
  better on your data you either use the closed model with RAG, tools and prompting, or you
  fine-tune an open-weight model. Chapter 11 walks through the choice.
- OpenAI's self-serve fine-tuning API shut down on 15 December 2026. Google Vertex still offers
  Gemini tuning; on Amazon Bedrock the only tunable Claude model is Claude 3 Haiku.
- The MCP spec in use is 2026-07-28, and the Python SDK v2 calls `FastMCP` `MCPServer`.

Model names, prices and limits change every few months. The mechanics in these files change slowly.
