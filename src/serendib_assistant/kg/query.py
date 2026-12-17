"""knowledge_graph_query(question): the agent's knowledge graph tool (R3).

The question is matched to one of a few FIXED SPARQL templates. The LLM never
writes SPARQL itself: a fixed query cannot be tricked into reading or changing
something else (docs/SECURITY_AND_PRIVACY.md, strict tool allow-lists).

Templates (Session 2: SPARQL; Session 4: "graph first, then text"):
1. FEE_QUERY: the amount of a fee, with its document and page.
2. PRODUCTS_QUERY: the products an institution offers. It uses the property
   path rdfs:subClassOf* from Session 2, so savings accounts, credit cards
   and so on all count as banking products.
3. RULES_QUERY: the regulations of an institution with their dates.

The result has the same shape as document_search (contract C3), so the
answer step can cite a graph fact like a passage, and validation.py checks it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from rdflib import RDFS, Graph, URIRef

from serendib_assistant.kg.build import SB

PREFIXES = """
PREFIX sb: <https://serendib.example/kg#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""

FEE_QUERY = PREFIXES + """
SELECT ?feeName ?amountText ?amountLKR ?page ?chunkId ?doc ?docTitle
       ?publisher ?url ?productName
WHERE {
  ?product sb:hasFee ?fee ; rdfs:label ?productName .
  ?fee rdfs:label ?feeName ;
       sb:amountText ?amountText ;
       sb:describedIn ?doc ;
       sb:chunkId ?chunkId .
  OPTIONAL { ?fee sb:amountLKR ?amountLKR }
  OPTIONAL { ?fee sb:page ?page }
  ?doc rdfs:label ?docTitle ; sb:publisherName ?publisher .
  OPTIONAL { ?doc sb:sourceUrl ?url }
}
"""

PRODUCTS_QUERY = PREFIXES + """
SELECT ?productName ?doc ?docTitle ?publisher ?url ?page ?chunkId ?chunkText
WHERE {
  ?institution sb:offersProduct ?product .
  ?product a/rdfs:subClassOf* sb:BankingProduct ;
           rdfs:label ?productName ;
           sb:describedIn ?doc ;
           sb:page ?page ;
           sb:chunkId ?chunkId ;
           sb:chunkText ?chunkText .
  ?doc rdfs:label ?docTitle ; sb:publisherName ?publisher .
  OPTIONAL { ?doc sb:sourceUrl ?url }
}
ORDER BY ?productName
"""

RULES_QUERY = PREFIXES + """
SELECT ?doc ?docTitle ?publisher ?url ?published ?effective
WHERE {
  ?doc a sb:Regulation ; sb:publishedBy ?institution ;
       rdfs:label ?docTitle ; sb:publisherName ?publisher .
  OPTIONAL { ?doc sb:sourceUrl ?url }
  OPTIONAL { ?doc sb:publicationDate ?published }
  OPTIONAL { ?doc sb:hasEffectiveDate ?effective }
}
ORDER BY ?effective
"""

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by can do does for from how i in is it its me my "
    "of on or the to what which who will with you your fee fees charge "
    "charges bank card cards rs lkr".split()
)
EMPTY = {"facts": [], "evidence": [], "citations": [], "sparql": ""}


def words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower().replace("'", "")) if w not in _STOP}


def load_graph(path: Path) -> Graph:
    graph = Graph()
    graph.parse(path, format="turtle")
    return graph


def _record(record_id: str, text: str, row: Any) -> tuple[dict, dict]:
    """One evidence + citation pair, in the same shape as document_search."""
    title, publisher = str(row.docTitle), str(row.publisher)
    page = int(row.page) if getattr(row, "page", None) is not None else None
    location = {"source": f"{publisher}: {title}", "page": page, "section": None}
    details = {"title": title, "publisher": publisher,
               "url": str(row.url) if row.url is not None else ""}
    evidence = {"id": record_id, "text": text, **location, **details,
                "document_id": str(row.doc).split("#")[-1]}
    citation = {"id": f"cite-{record_id}", "evidence_id": record_id,
                **location, **details}
    return evidence, citation


def _best_fees(graph: Graph, question: str, limit: int = 2) -> list[URIRef]:
    """Fees whose name shares the most words with the question."""
    asked = words(question)
    scored = []
    for fee in graph.subjects(predicate=SB.amountText):
        name = words(str(graph.value(fee, RDFS.label, default="")))
        overlap = len(asked & name)
        # at least 2 shared words, or all words of a one-word name
        if overlap >= 2 or (name and overlap == len(name)):
            scored.append((overlap, str(fee), fee))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [fee for _, _, fee in scored[:limit]]


def _institutions(graph: Graph, question: str) -> list[URIRef]:
    asked = words(question)
    found = []
    for institution in graph.subjects(predicate=SB.offersProduct, unique=True):
        name = words(str(graph.value(institution, RDFS.label, default="")))
        if name and name <= asked | {"sri", "lanka", "of"}:
            found.append(institution)
    for institution in graph.objects(predicate=SB.publishedBy, unique=True):
        name = words(str(graph.value(institution, RDFS.label, default="")))
        if institution not in found and (name & asked) >= {"central"}:
            found.append(institution)
    return found


def query_fees(graph: Graph, question: str) -> dict[str, Any]:
    result = {"facts": [], "evidence": [], "citations": [], "sparql": FEE_QUERY}
    for fee in _best_fees(graph, question):
        for row in graph.query(FEE_QUERY, initBindings={"fee": fee}):
            amount = ""
            if row.amountLKR is not None:  # 750.0 -> 750
                amount = f" (LKR {Decimal(str(row.amountLKR)).normalize():f})"
            text = (f"{row.publisher}, {row.docTitle}: {row.feeName} = "
                    f"{row.amountText}{amount}.")
            record_id = f"kg-{str(fee).split('#')[-1]}"
            evidence, citation = _record(record_id, text, row)
            evidence["chunk_id"] = str(row.chunkId)
            result["evidence"].append(evidence)
            result["citations"].append(citation)
            result["facts"].append({
                "subject": str(row.feeName), "predicate": "amount",
                "object": str(row.amountText), "product": str(row.productName),
                "document_id": evidence["document_id"], "page": evidence["page"],
            })
    return result


def query_products(graph: Graph, institution: URIRef) -> dict[str, Any]:
    result = {"facts": [], "evidence": [], "citations": [], "sparql": PRODUCTS_QUERY}
    name = str(graph.value(institution, RDFS.label))

    for row in graph.query(
        PRODUCTS_QUERY,
        initBindings={"institution": institution},
    ):
        record_id = f"kg-offers-{str(row.doc).split('#')[-1]}"
        text = f"{name} product information from {row.docTitle}: {str(row.chunkText)}"
        evidence, citation = _record(record_id, text, row)
        evidence["chunk_id"] = str(row.chunkId)

        result["evidence"].append(evidence)
        result["citations"].append(citation)
        result["facts"].append({
            "subject": name,
            "predicate": "offersProduct",
            "object": str(row.productName),
            "document_id": evidence["document_id"],
            "page": evidence["page"],
            "chunk_id": str(row.chunkId),
        })

    return result

def query_rules(graph: Graph, institution: URIRef) -> dict[str, Any]:
    result = {"facts": [], "evidence": [], "citations": [], "sparql": RULES_QUERY}
    for row in graph.query(RULES_QUERY, initBindings={"institution": institution}):
        dates = []
        if row.published is not None:
            dates.append(f"issued {row.published}")
        if row.effective is not None:
            dates.append(f"takes effect {row.effective}")
        text = f"{row.publisher} published '{row.docTitle}'"
        text += f" ({', '.join(dates)})." if dates else "."
        record_id = f"kg-rule-{str(row.doc).split('#')[-1]}"
        evidence, citation = _record(record_id, text, row)
        result["evidence"].append(evidence)
        result["citations"].append(citation)
        result["facts"].append({"subject": str(row.docTitle),
                                "predicate": "hasEffectiveDate",
                                "object": str(row.effective or ""),
                                "document_id": evidence["document_id"], "page": None})
    return result


def make_knowledge_graph_query(graph: Graph) -> Callable[[str], dict[str, Any]]:
    """Wrap the graph in the one-argument function the agent expects."""

    def knowledge_graph_query(question: str) -> dict[str, Any]:
        lower = question.lower()
        if re.search(r"\b(rule|rules|regulation|regulations|guideline|guidelines|"
                     r"effective|in force)\b", lower):
            for institution in _institutions(graph, question):
                result = query_rules(graph, institution)
                if result["evidence"]:
                    return result
        if re.search(r"\b(products?|accounts|offer|offers|provide)\b", lower):
            for institution in _institutions(graph, question):
                result = query_products(graph, institution)
                if result["evidence"]:
                    return result
        result = query_fees(graph, question)
        return result if result["evidence"] else dict(EMPTY)

    return knowledge_graph_query


def create_knowledge_graph_query(path: Path) -> Callable[[str], dict[str, Any]]:
    """Ready to use: load data/kg/serendib.ttl, or answer nothing if missing."""
    if not Path(path).is_file():
        return lambda question: dict(EMPTY)
    return make_knowledge_graph_query(load_graph(path))
