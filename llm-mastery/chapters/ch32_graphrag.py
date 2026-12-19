"""Chapter 32 - Ontology-driven GraphRAG on your own data (runs offline).

Pipeline (same steps as Microsoft GraphRAG / neo4j-graphrag, small enough to read):
  1. ontology -> extraction schema (allowed node types + allowed patterns)
  2. chunk your documents (here: six short claim files)
  3. extract entities + relations CONSTRAINED by the schema
     (offline: a rule extractor; with LLM_PROVIDER set: an LLM with a JSON
      schema + one "gleaning" pass that asks what was missed)
  4. strict pruning: drop anything the ontology does not allow
  5. entity resolution: "ACME Appliances" == "Acme Appliances Inc."
  6. build the graph (networkx), keep provenance (chunk ids) on every edge
  7. communities (Louvain) + one summary per community
  8. retrieval: LOCAL (entity + neighbours + source chunks),
     GLOBAL (map-reduce over community summaries), PATH (multi-hop)
  9. grounded answer that cites chunk ids

Run:  python3 -m chapters.ch32_graphrag
"""
from __future__ import annotations

import difflib
import json
import re
from collections import defaultdict

import networkx as nx
import numpy as np

from common.embeddings import get_embedder
from common.llm import get_llm

# ------------------------------------------------------------ "your own data"
CHUNKS = {
    "c1": "Claim CLM-101 was filed by Maria Lopez under homeowners policy HO-3-5521 for water "
          "damage from a burst pipe. Adjuster Tom Reed approved 12,500 dollars.",
    "c2": "Policy HO-3-5521 is held by Maria Lopez. It includes Coverage A with a 400,000 dollar "
          "limit and a hurricane deductible of 2 percent.",
    "c3": "Claim CLM-102 under policy HO-3-5521 reports a kitchen fire caused by a dishwasher. "
          "The insurer opened subrogation against ACME Appliances.",
    "c4": "Claim CLM-205 was filed by Dev Patel under auto policy PA-7781 after a collision. "
          "Policy PA-7781 has liability limits of 100/300/100.",
    "c5": "Dev Patel also holds homeowners policy HO-3-9034, which excludes flood. Claim CLM-206 "
          "for flood damage under HO-3-9034 was denied by adjuster Tom Reed.",
    "c6": "Acme Appliances Inc. makes the DW-200 dishwasher, recalled in 2026 after kitchen fires.",
}

# ------------------------------------------------------------ 1. schema
# In real life this comes from ontology_to_extraction_schema() in ch31.
SCHEMA = {
    "node_types": ["Claim", "Policy", "Person", "Organization", "Peril"],
    "patterns": {("Claim", "CLAIM_UNDER_POLICY", "Policy"), ("Claim", "FILED_BY", "Person"),
                 ("Policy", "HAS_POLICYHOLDER", "Person"), ("Claim", "CAUSED_BY", "Peril"),
                 ("Policy", "EXCLUDES", "Peril"), ("Claim", "HANDLED_BY", "Person"),
                 ("Claim", "SUBROGATION_AGAINST", "Organization")},
}

EXTRACTION_PROMPT = """You extract a knowledge graph. Use ONLY these node types:
{nodes}
and ONLY these relationship patterns (source, TYPE, target):
{patterns}
Return JSON: {{"entities":[{{"name":..,"type":..}}],
 "relations":[{{"source":..,"type":..,"target":..}}]}}
Text:
{text}"""

GLEAN_PROMPT = "Some entities or relations were missed in the last extraction. Add only the missing ones, same JSON format."


# ------------------------------------------------------------ 3. extraction
PERILS = {"water damage": "water damage", "burst pipe": "water damage", "fire": "fire",
          "collision": "collision", "flood": "flood"}
PEOPLE = ["Maria Lopez", "Dev Patel", "Tom Reed"]
ORGS = [r"ACME Appliances", r"Acme Appliances Inc\."]


def rule_extract(text: str) -> dict:
    """Offline stand-in for the LLM. Same output format as the LLM version."""
    ents, rels = [], []
    claims = list(dict.fromkeys(re.findall(r"CLM-\d+", text)))          # dedupe, keep order
    pols = list(dict.fromkeys(re.findall(r"\b(?:HO-3-\d+|PA-\d+)\b", text)))
    people = [p for p in PEOPLE if p in text]
    orgs = [m.group(0) for o in ORGS for m in re.finditer(o, text)]
    perils = sorted({v for k, v in PERILS.items() if k in text.lower()})
    ents += [{"name": n, "type": "Claim"} for n in claims]
    ents += [{"name": n, "type": "Policy"} for n in pols]
    ents += [{"name": n, "type": "Person"} for n in people]
    ents += [{"name": n, "type": "Organization"} for n in orgs]
    ents += [{"name": n, "type": "Peril"} for n in perils]
    for c in claims:
        for p in pols:
            rels.append({"source": c, "type": "CLAIM_UNDER_POLICY", "target": p})
        for per in perils:
            rels.append({"source": c, "type": "CAUSED_BY", "target": per})
        for o in orgs:
            if "subrogation" in text.lower():
                rels.append({"source": c, "type": "SUBROGATION_AGAINST", "target": o})
        for person in people:
            if re.search(rf"(adjuster|approved|denied by)[^.]*{person}|{person}[^.]*(approved|denied)", text, re.I):
                rels.append({"source": c, "type": "HANDLED_BY", "target": person})
            elif re.search(rf"filed by {person}", text):
                rels.append({"source": c, "type": "FILED_BY", "target": person})
    for p in pols:
        for person in people:
            if re.search(rf"(held by {person}|{person}[^.]*holds[^.]*{p}|{p} is held by {person})", text):
                rels.append({"source": p, "type": "HAS_POLICYHOLDER", "target": person})
        if "excludes flood" in text:
            rels.append({"source": p, "type": "EXCLUDES", "target": "flood"})
    for o in orgs:  # not in the ontology -> will be pruned (shows strict mode)
        if "makes" in text:
            rels.append({"source": o, "type": "MAKES", "target": "DW-200"})
    return {"entities": ents, "relations": rels}


def llm_extract(text: str, llm) -> dict:
    """Ontology-constrained LLM extraction + one gleaning pass (GraphRAG trick)."""
    prompt = EXTRACTION_PROMPT.format(nodes=", ".join(SCHEMA["node_types"]),
                                      patterns="\n".join(map(str, sorted(SCHEMA["patterns"]))), text=text)
    msgs = [{"role": "user", "content": prompt}]
    first = json.loads(llm.chat(msgs, temperature=0).text)
    msgs += [{"role": "assistant", "content": json.dumps(first)}, {"role": "user", "content": GLEAN_PROMPT}]
    try:
        more = json.loads(llm.chat(msgs, temperature=0).text)
    except json.JSONDecodeError:
        more = {}
    return {k: first.get(k, []) + more.get(k, []) for k in ("entities", "relations")}


# ------------------------------------------------------------ 4. pruning
def prune(ex: dict) -> tuple[dict, list[str]]:
    types = {e["name"]: e["type"] for e in ex["entities"] if e["type"] in SCHEMA["node_types"]}
    kept, dropped = [], []
    for r in ex["relations"]:
        pat = (types.get(r["source"]), r["type"], types.get(r["target"]))
        (kept if pat in SCHEMA["patterns"] else dropped).append(r)
    return ({"entities": [{"name": n, "type": t} for n, t in types.items()], "relations": kept},
            [f"{r['source']} -{r['type']}-> {r['target']}" for r in dropped])


# ------------------------------------------------------------ 5. resolution
def canonical(name: str, known: list[str]) -> str:
    """Normalise, then fuzzy-match against names we already have."""
    norm = re.sub(r"\b(inc|ltd|llc|corp)\b\.?", "", name.lower()).strip(" .")
    for k in known:
        k_norm = re.sub(r"\b(inc|ltd|llc|corp)\b\.?", "", k.lower()).strip(" .")
        if difflib.SequenceMatcher(None, norm, k_norm).ratio() > 0.9:
            return k
    return name


# ------------------------------------------------------------ 6. graph
def build_graph(extractor) -> tuple[nx.MultiDiGraph, list[str]]:
    G = nx.MultiDiGraph()
    pruned_all = []
    for cid, text in CHUNKS.items():
        ex, pruned = prune(extractor(text))
        pruned_all += pruned
        names = {}
        for e in ex["entities"]:
            name = canonical(e["name"], list(G.nodes))
            names[e["name"]] = name
            if name not in G:
                G.add_node(name, type=e["type"], chunks=set())
            G.nodes[name]["chunks"].add(cid)
        for r in ex["relations"]:
            G.add_edge(names[r["source"]], names[r["target"]], type=r["type"], chunk=cid)
    return G, pruned_all


# ------------------------------------------------------------ 7. communities
def communities(G) -> list[dict]:
    comms = nx.community.louvain_communities(G.to_undirected(), seed=7)
    out = []
    for i, nodes in enumerate(comms):
        facts = [f"{u} {d['type'].lower().replace('_', ' ')} {v}"
                 for u, v, d in G.edges(data=True) if u in nodes and v in nodes]
        # With a real LLM you would ask it to write this summary.
        out.append({"id": f"C{i}", "nodes": sorted(nodes),
                    "summary": f"Community about {', '.join(sorted(nodes)[:4])}. " + "; ".join(facts) + "."})
    return out


# ------------------------------------------------------------ 8. retrieval
def local_search(G, question: str) -> tuple[list[str], set[str]]:
    hits = [n for n in G if n.lower() in question.lower()]
    facts, chunks = [], set()
    for n in hits:
        for u, v, d in list(G.out_edges(n, data=True)) + list(G.in_edges(n, data=True)):
            facts.append(f"{u} -{d['type']}-> {v} [{d['chunk']}]")
            chunks.add(d["chunk"])
    return facts, chunks


GLOBAL_MAP_PROMPT = """Community summary:
{summary}
Question: {question}
Return JSON {{"partial_answer": str, "helpfulness": 0-100}}"""


def global_search(comms, G, question: str, llm) -> tuple[list[tuple[int, str]], str]:
    """MAP: every community answers the question on its own + rates helpfulness.
    REDUCE: drop zero-scored answers, combine the rest, best first."""
    partials = []
    for c in comms:
        if llm.name == "mock":   # offline: derive the partial answer from the graph
            claims = [n for n in c["nodes"] if G.nodes[n]["type"] == "Claim"]
            perils = [n for n in c["nodes"] if G.nodes[n]["type"] == "Peril"]
            extra = [d["type"].lower().replace("_", " ") for u, v, d in G.edges(data=True)
                     if u in c["nodes"] and d["type"] in ("SUBROGATION_AGAINST", "EXCLUDES")]
            score = 100 if claims else 0
            text = f"{'/'.join(perils) or 'other'} -> {', '.join(claims)}" + (f" ({', '.join(extra)})" if extra else "")
        else:
            out = json.loads(llm.chat([{"role": "user", "content": GLOBAL_MAP_PROMPT.format(
                summary=c["summary"], question=question)}], temperature=0).text)
            score, text = int(out.get("helpfulness", 0)), out.get("partial_answer", "")
        if score > 0:
            partials.append((score, f"{c['id']}: {text}"))
    partials.sort(reverse=True)
    final = "Themes: " + "; ".join(t.split(": ", 1)[1] for _, t in partials)
    return partials, final


def path_search(G, a: str, b: str) -> list[str]:
    path = nx.shortest_path(G.to_undirected(), a, b)
    steps = []
    for u, v in zip(path, path[1:]):
        d = G.get_edge_data(u, v) or G.get_edge_data(v, u)
        d = next(iter(d.values()))
        steps.append(f"{u} -{d['type']}- {v} [{d['chunk']}]")
    return steps


def answer(llm, question: str, facts: list[str]) -> str:
    if llm.name == "mock":   # offline: an extractive answer that keeps the citations
        return "; ".join(facts)
    prompt = (f"Answer only from the facts. Cite [chunk ids].\nQuestion: {question}\n"
              "Context:\n" + "\n".join(f.replace(" -", " ").replace("-> ", " ") + "." for f in facts))
    return llm.complete(prompt)


def main():
    llm, emb = get_llm(), get_embedder()
    extractor = rule_extract if llm.name == "mock" else (lambda t: llm_extract(t, llm))
    G, pruned = build_graph(extractor)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print("Resolved 'ACME Appliances' + 'Acme Appliances Inc.' ->",
          [n for n in G if "ppliances" in n])
    print("Pruned (not in ontology):", pruned)

    comms = communities(G)
    print(f"\n{len(comms)} communities:")
    for c in comms:
        print(f"  {c['id']}: {c['nodes']}")

    q1 = "Which claims did Tom Reed handle?"
    facts, chunks = local_search(G, q1)
    print(f"\nLOCAL  Q: {q1}")
    for f in facts:
        print("   ", f)
    print("    answer:", answer(llm, q1, facts))
    print("    sources:", sorted(chunks))

    q2 = "What are the main themes across all claims?"
    print(f"\nGLOBAL Q: {q2}")
    partials, final = global_search(comms, G, q2, llm)
    for score, text in partials:
        print(f"   map [{score:3d}] {text}")
    print("   reduce ->", final)

    q3 = "Whose claim led to subrogation against ACME Appliances?"
    print(f"\nPATH   Q: {q3}")
    for step in path_search(G, "ACME Appliances", "Maria Lopez"):
        print("   ", step)
    print("   vector RAG top chunk only has half the story:",
          max(CHUNKS, key=lambda k: float(np.dot(emb.encode(q3), emb.encode(CHUNKS[k])))))


# ------------------------------------------------------------ real Neo4j
def neo4j_equivalent():  # pragma: no cover - needs a running Neo4j + API key
    """The same pipeline with neo4j-graphrag (pip install neo4j-graphrag):

    from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
    from neo4j_graphrag.retrievers import VectorCypherRetriever
    from neo4j_graphrag.generation import GraphRAG
    kg = SimpleKGPipeline(llm=llm, driver=driver, embedder=embedder,
                          schema=ontology_to_extraction_schema(g))   # strict
    await kg.run_async(text=open("claims.txt").read())
    expand = '''MATCH (node)<-[:FROM_CHUNK]-(e)-[r]-(n)
                RETURN node.text AS text, collect(e.name+' '+type(r)+' '+n.name) AS facts'''
    rag = GraphRAG(llm=llm, retriever=VectorCypherRetriever(
                   driver, index_name="chunk_vec", retrieval_query=expand, embedder=embedder))
    print(rag.search("Whose claim led to subrogation?", return_context=True).answer)
    """


if __name__ == "__main__":
    main()
