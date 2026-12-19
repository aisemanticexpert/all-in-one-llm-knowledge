"""Chapter 31 - Ontology & knowledge-graph basics for LLM engineers.

What you see when you run it:
  1. a tiny OWL ontology (Party, Person, Organization, Policy, Coverage, Claim, Peril)
     written in Turtle and loaded with rdflib;
  2. instance data (the actual facts) in the same graph;
  3. SPARQL queries, including one that uses the class hierarchy
     (a Person is found when you ask for a Party);
  4. SHACL-style checks written in plain Python (closed-world rules the
     open-world OWL file cannot enforce);
  5. a converter that turns the ontology into the extraction schema an LLM
     knowledge-graph builder (e.g. neo4j-graphrag SimpleKGPipeline) needs.

Run:  python3 -m chapters.ch31_ontology_kg
"""
from __future__ import annotations

from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD, URIRef

INS = Namespace("https://ont.example.com/ins#")
DATA = Namespace("https://data.example.com/")

# ---------------------------------------------------------------- 1. ontology
# Classes, properties, domains/ranges. This is the "meaning" layer.
ONTOLOGY_TTL = """
@prefix ins:  <https://ont.example.com/ins#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .

ins:Party        a owl:Class ; rdfs:comment "A person or organisation in a contract." .
ins:Person       a owl:Class ; rdfs:subClassOf ins:Party .
ins:Organization a owl:Class ; rdfs:subClassOf ins:Party .
ins:Person owl:disjointWith ins:Organization .
ins:Policy   a owl:Class ; rdfs:comment "An insurance contract." .
ins:Coverage a owl:Class ; rdfs:comment "A promise to pay for a kind of loss." .
ins:Claim    a owl:Class ; rdfs:comment "A request to be paid for a loss." .

# Perils are a code list -> SKOS concepts (individuals, not classes)
ins:PerilScheme a skos:ConceptScheme .
ins:Fire  a skos:Concept ; skos:prefLabel "fire"@en  ; skos:inScheme ins:PerilScheme .
ins:Flood a skos:Concept ; skos:prefLabel "flood"@en ; skos:altLabel "rising water"@en ;
          skos:inScheme ins:PerilScheme .

ins:hasPolicyholder  a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Party .
ins:hasCoverage      a owl:ObjectProperty ; rdfs:domain ins:Policy ; rdfs:range ins:Coverage .
ins:claimUnderPolicy a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Policy .
ins:filedBy          a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range ins:Party .
ins:coversPeril      a owl:ObjectProperty ; rdfs:domain ins:Coverage ; rdfs:range skos:Concept .
ins:causedBy         a owl:ObjectProperty ; rdfs:domain ins:Claim  ; rdfs:range skos:Concept .

ins:policyNumber a owl:DatatypeProperty ; rdfs:domain ins:Policy   ; rdfs:range xsd:string .
ins:limitAmount  a owl:DatatypeProperty ; rdfs:domain ins:Coverage ; rdfs:range xsd:decimal .
ins:claimAmount  a owl:DatatypeProperty ; rdfs:domain ins:Claim    ; rdfs:range xsd:decimal .
"""


def build_graph() -> Graph:
    g = Graph()
    g.parse(data=ONTOLOGY_TTL, format="turtle")
    g.bind("ins", INS)
    g.bind("data", DATA)
    # ------------------------------------------------------------ 2. facts
    maria, acme = DATA["maria-lopez"], DATA["acme-appliances"]
    pol, cov = DATA["HO-3-5521"], DATA["HO-3-5521-covA"]
    c1, c2 = DATA["CLM-101"], DATA["CLM-102"]
    g.add((maria, RDF.type, INS.Person))
    g.add((acme, RDF.type, INS.Organization))
    g.add((pol, RDF.type, INS.Policy))
    g.add((pol, INS.policyNumber, Literal("HO-3-5521")))
    g.add((pol, INS.hasPolicyholder, maria))
    g.add((pol, INS.hasCoverage, cov))
    g.add((cov, RDF.type, INS.Coverage))
    g.add((cov, INS.coversPeril, INS.Fire))
    g.add((cov, INS.limitAmount, Literal(400000, datatype=XSD.decimal)))
    for c, amt, peril in [(c1, 12500, INS.Fire), (c2, 9000, INS.Flood)]:
        g.add((c, RDF.type, INS.Claim))
        g.add((c, INS.claimUnderPolicy, pol))
        g.add((c, INS.filedBy, maria))
        g.add((c, INS.causedBy, peril))
        g.add((c, INS.claimAmount, Literal(amt, datatype=XSD.decimal)))
    # A broken claim on purpose: no policy, negative amount -> caught by checks
    bad = DATA["CLM-999"]
    g.add((bad, RDF.type, INS.Claim))
    g.add((bad, INS.claimAmount, Literal(-50, datatype=XSD.decimal)))
    return g


# ---------------------------------------------------------------- 3. SPARQL
Q_PARTIES = """
PREFIX ins:  <https://ont.example.com/ins#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?who ?cls WHERE {
  ?who a ?cls .
  ?cls rdfs:subClassOf* ins:Party .      # walk the class hierarchy
}"""

Q_UNCOVERED = """
PREFIX ins: <https://ont.example.com/ins#>
SELECT ?claim ?peril WHERE {
  ?claim a ins:Claim ;
         ins:causedBy ?peril ;
         ins:claimUnderPolicy ?pol .
  FILTER NOT EXISTS {                    # no coverage on that policy covers the peril
    ?pol ins:hasCoverage/ins:coversPeril ?peril .
  }
}"""


def local(u) -> str:
    return str(u).split("#")[-1].split("/")[-1]


# ---------------------------------------------------------------- 4. checks
def shacl_like_checks(g: Graph) -> list[str]:
    """Closed-world rules. OWL alone would NOT flag these (open world:
    a missing policy is just 'unknown'). SHACL or code like this does."""
    errors = []
    for claim in g.subjects(RDF.type, INS.Claim):
        pols = list(g.objects(claim, INS.claimUnderPolicy))
        if len(pols) != 1:
            errors.append(f"{local(claim)}: needs exactly 1 claimUnderPolicy, found {len(pols)}")
        for amt in g.objects(claim, INS.claimAmount):
            if float(amt) < 0:
                errors.append(f"{local(claim)}: claimAmount {amt} must be >= 0")
    return errors


# ---------------------------------------------------------------- 5. schema
XSD2NEO = {XSD.string: "STRING", XSD.integer: "INTEGER", XSD.decimal: "FLOAT",
           XSD.boolean: "BOOLEAN", XSD.date: "DATE"}


def to_rel(name: str) -> str:            # claimUnderPolicy -> CLAIM_UNDER_POLICY
    return "".join("_" + ch if ch.isupper() else ch for ch in name).upper().lstrip("_")


def ontology_to_extraction_schema(g: Graph) -> dict:
    """OWL -> the dict that neo4j-graphrag's SimpleKGPipeline(schema=...) accepts.
    Classes -> node types, object properties (domain/range) -> patterns,
    datatype properties -> node properties. additional_* = False means STRICT:
    the builder prunes anything the ontology does not allow."""
    props: dict[str, list] = {}
    for p in g.subjects(RDF.type, OWL.DatatypeProperty):
        dom, rng = g.value(p, RDFS.domain), g.value(p, RDFS.range)
        if dom is not None:
            props.setdefault(local(dom), []).append({"name": local(p), "type": XSD2NEO.get(rng, "STRING")})
    node_types = [{"label": local(c), "description": str(g.value(c, RDFS.comment) or ""),
                   "properties": props.get(local(c), [])}
                  for c in sorted(g.subjects(RDF.type, OWL.Class)) if isinstance(c, URIRef)]
    node_types.append({"label": "Peril", "description": "SKOS peril concept", "properties": []})
    rels, patterns = set(), []
    for p in g.subjects(RDF.type, OWL.ObjectProperty):
        rel = to_rel(local(p))
        rels.add(rel)
        dom, rng = local(g.value(p, RDFS.domain)), local(g.value(p, RDFS.range))
        patterns.append((dom, rel, "Peril" if rng == "Concept" else rng))
    return {"node_types": node_types, "relationship_types": sorted(rels), "patterns": sorted(patterns),
            "additional_node_types": False, "additional_relationship_types": False,
            "additional_patterns": False}


def main():
    g = build_graph()
    print(f"Graph has {len(g)} triples "
          f"({len(list(g.subjects(RDF.type, OWL.Class)))} classes).\n")
    print("Every party (Person found via rdfs:subClassOf*):")
    for who, cls in g.query(Q_PARTIES):
        print(f"  {local(who):18s} is a {local(cls)}")
    print("\nClaims whose peril is NOT covered by their policy:")
    for claim, peril in g.query(Q_UNCOVERED):
        print(f"  {local(claim)} -> {local(peril)}  (flag for coverage review)")
    print("\nSHACL-style closed-world checks:")
    for e in shacl_like_checks(g):
        print("  VIOLATION", e)
    schema = ontology_to_extraction_schema(g)
    print("\nExtraction schema for an LLM KG builder:")
    print("  node_types:", [n["label"] for n in schema["node_types"]])
    for pat in schema["patterns"]:
        print("  pattern:", pat)


if __name__ == "__main__":
    main()
