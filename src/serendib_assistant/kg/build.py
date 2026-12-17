"""Build the knowledge graph by code from the source register and the chunks.

R3 says at least part of the graph must be built from the documents by code.
We use simple rules, not an LLM, so every fact can be checked:

- the register gives documents, institutions, dates and product types;
- fee tables (chunks with content_type "table") give fees and their amounts.

Every fee keeps its provenance: the document, the page and the chunk id, so
an answer that uses it can cite the page (Session 2: "follow the edges").
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace, URIRef

SB = Namespace("https://serendib.example/kg#")

# Register category -> product class. Other categories have no product.
PRODUCT_CLASSES = {
    "savings": SB.SavingsAccount,
    "fixed_deposit": SB.FixedDeposit,
    "credit_card": SB.CreditCard,
    "personal_loan": SB.PersonalLoan,
}
DOCUMENT_CLASSES = {"regulation": SB.Regulation, "complaints": SB.ComplaintProcedure}


def slug(text: str) -> str:
    """Make a safe IRI name: "People's Bank" -> "peoples-bank"."""
    text = text.lower().replace("'", "").replace("’", "")
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-") or "unknown"


def is_approved(row: dict[str, str]) -> bool:
    """Only documents the search also uses go into the graph."""
    return row.get("approval_status", "").strip().lower() == "approved"


def add_document(graph: Graph, row: dict[str, str]) -> None:
    """Facts about one register row: document, institution, product."""
    doc = SB[row["document_id"].strip()]
    category = row.get("category", "").strip()
    institution_name = row.get("institution", "").strip()
    institution = SB[f"inst-{slug(institution_name)}"]

    graph.add((doc, RDF.type, DOCUMENT_CLASSES.get(category, SB.Document)))
    graph.add((doc, RDFS.label, Literal(row["document_title"].strip())))
    graph.add((doc, SB.category, Literal(category)))
    graph.add((doc, SB.publisherName, Literal(row.get("publisher", "").strip())))
    graph.add((doc, SB.publishedBy, institution))
    if row.get("source_url", "").strip():
        graph.add((doc, SB.sourceUrl, Literal(row["source_url"].strip(),
                                              datatype=XSD.anyURI)))
    for column, predicate in (("publication_date", SB.publicationDate),
                              ("effective_date", SB.hasEffectiveDate)):
        value = row.get(column, "").strip()
        if value:
            graph.add((doc, predicate, Literal(value, datatype=XSD.date)))

    graph.add((institution, RDF.type, SB.Institution))
    graph.add((institution, RDFS.label, Literal(institution_name)))

    product_class = PRODUCT_CLASSES.get(category)
    if product_class is not None:
        product = product_iri(row["document_id"].strip())
        product_label = (
            "Credit Card"
            if "tariff" in row["document_title"].lower()
            else row["document_title"].strip()
        )
        graph.add((product, RDF.type, product_class))
        graph.add((product, RDFS.label, Literal(product_label)))
        graph.add((product, SB.describedIn, doc))
        graph.add((institution, SB.offersProduct, product))

def product_iri(document_id: str) -> URIRef:
    return SB[f"product-{document_id}"]


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.split(" | ")]


def _number(text: str) -> Decimal | None:
    """ "1,500" -> 1500. Anything else (Free, 2.5%, N/A) -> None."""
    try:
        return Decimal(text.replace(",", "").strip())
    except InvalidOperation:
        return None


def fee_rows(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """Read fee rows from one table chunk.

    Our pipeline writes one table row per line, cells joined by " | ", header
    rows first: "9 | PIN Replacement Fee Rs. | 200 | 200". A data row starts
    with its row number. The last header row names the amount columns.
    """
    header: list[str] = []
    rows = []
    for line in str(chunk.get("text", "")).splitlines():
        cells = _cells(line)
        if len(cells) < 3:
            continue
        number = cells[0].rstrip(".")
        if not number.isdigit():
            header = cells  # a header row (the last one wins)
            continue
        name = re.sub(r"\(?\s*(Rs\.?|LKR)\s*\)?\s*$", "", cells[1]).strip()
        if not name:
            continue
        columns = header[2:] if len(header) == len(cells) else []
        amounts = cells[2:]
        rows.append({
            "row": int(number),
            "name": name,
            "in_rupees": bool(re.search(r"\b(Rs|LKR)\b", line + " ".join(header))),
            "amounts": amounts,
            "columns": columns,
        })
    return rows

def add_product_chunk_metadata(
    graph: Graph,
    chunks: list[dict[str, Any]],
) -> None:
    """Attach the first descriptive text chunk to each product."""
    attached = set()

    for chunk in chunks:
        if chunk.get("content_type") != "text":
            continue

        document_id = chunk.get("document_id")
        if not document_id:
            continue

        product = product_iri(document_id)

        if product in attached or (product, RDF.type, None) not in graph:
            continue

        page = chunk.get("page")
        if page is not None:
            graph.add((product, SB.page, Literal(int(page))))

        graph.add((product, SB.chunkId, Literal(chunk["chunk_id"])))
        graph.add((product, SB.chunkText, Literal(chunk.get("text", ""))))

        attached.add(product)

def add_fees(graph: Graph, chunk: dict[str, Any]) -> int:
    """Add the fees found in one table chunk. Returns how many."""
    document_id = chunk["document_id"]
    product = product_iri(document_id)
    if (product, RDF.type, None) not in graph:
        return 0  # not a product document (for example a regulation)

    added = 0
    for row in fee_rows(chunk):
        fee = SB[f"fee-{document_id}-p{chunk.get('page') or 0}-r{row['row']}"]
        if row["columns"]:
            pairs = zip(row["columns"], row["amounts"])
            text = "; ".join(f"{column}: {amount}" for column, amount in pairs)
        else:
            text = "; ".join(row["amounts"])
        graph.add((fee, RDF.type, SB.Fee))
        graph.add((fee, RDFS.label, Literal(row["name"])))
        graph.add((fee, SB.amountText, Literal(text)))
        graph.add((fee, SB.rowNumber, Literal(row["row"])))
        graph.add((fee, SB.describedIn, SB[document_id]))
        graph.add((fee, SB.chunkId, Literal(chunk["chunk_id"])))
        if chunk.get("page"):
            graph.add((fee, SB.page, Literal(int(chunk["page"]))))
        numbers = {_number(a) for a in row["amounts"]}
        if row["in_rupees"] and len(numbers) == 1 and None not in numbers:
            # Same amount in every column: store it as one exact number.
            amount = Literal(numbers.pop(), datatype=XSD.decimal)
            graph.add((fee, SB.amountLKR, amount))
        graph.add((product, SB.hasFee, fee))
        added += 1
    return added


def build_graph(
    rows: list[dict[str, str]],
    chunks: list[dict[str, Any]],
    ontology_path: Path | None = None,
) -> Graph:
    """The whole graph: ontology + register facts + fee facts."""
    graph = Graph()
    graph.bind("sb", SB)
    if ontology_path is not None:
        graph.parse(ontology_path, format="turtle")

    approved = {row["document_id"].strip(): row for row in rows if is_approved(row)}
    for row in approved.values():
        add_document(graph, row)

    add_product_chunk_metadata(graph, chunks)

    for chunk in chunks:
        is_table = chunk.get("content_type") == "table"
        if is_table and chunk.get("document_id") in approved:
            add_fees(graph, chunk)
    return graph
