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
    return re.split(r"\s*\|\s*", line.strip())


def _number(text: str) -> Decimal | None:
    """ "1,500" -> 1500. Anything else (Free, 2.5%, N/A) -> None."""
    try:
        return Decimal(text.replace(",", "").strip())
    except InvalidOperation:
        return None




def fee_rows(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse fee rows, including wrapped labels and repeated row numbers."""
    header: list[str] = []
    rows: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    prefix_parts: list[str] = []
    saw_data = False
    pending_number_is_provisional = False

    def has_values(values: list[str]) -> bool:
        return any(value.strip() for value in values)

    def save_row():
        if pending is None or not pending["name"].strip():
            return

        pending["name"] = re.sub(
            r"\(?\s*(Rs\.?|LKR)\s*\)?\s*$",
            "",
            pending["name"].strip(),
        ).strip()
        rows.append(pending.copy())

    def make_row(number, name, amounts, columns):
        return {
            "row": number,
            "name": name.strip(),
            "in_rupees": bool(re.search(r"\b(Rs|LKR)\b", name)),
            "amounts": list(amounts),
            "columns": list(columns),
        }

    def merge_amounts(target, values):
        for index, value in enumerate(values):
            if value.strip() and index < len(target):
                target[index] = (
                    f"{target[index]} {value}".strip()
                    if target[index].strip()
                    else value.strip()
                )

    for line in str(chunk.get("text", "")).splitlines():
        cells = _cells(line)

        if not cells or not any(cell.strip() for cell in cells):
            continue

        first = cells[0].strip().rstrip(".")
        description = cells[1].strip() if len(cells) > 1 else ""
        amounts = cells[2:]

        if first.isdigit():
            number = int(first)
            saw_data = True

            if description:
                save_row()
                name = " ".join(prefix_parts + [description])
                prefix_parts.clear()
                pending = make_row(
                    number, name, amounts, header[2:] if header else []
                )
            elif (
                    not description
                    and pending is not None
                    and pending_number_is_provisional
            ):
                pending["row"] = number
                merge_amounts(pending["amounts"], amounts)
                pending_number_is_provisional = False

            elif prefix_parts or pending is None:
                save_row()
                pending = make_row(
                    number,
                    " ".join(prefix_parts),
                    amounts,
                    header[2:] if header else [],
                )
                pending_number_is_provisional = True
                prefix_parts.clear()

            elif has_values(amounts):
                # A repeated numbered entry with its own amounts.
                save_row()
                pending = make_row(
                    number, "", amounts, pending["columns"]
                )

            else:
                merge_amounts(pending["amounts"], amounts)
            continue

        if not saw_data and len(cells) >= 3:
            header = cells
            continue

        if not description:
            if pending is not None:
                merge_amounts(pending["amounts"], amounts)
            continue

        if pending is None:
            prefix_parts.append(description)
            continue

        if has_values(amounts):
            is_amount_continuation = bool(
                re.match(r"^(?:\d|%|LKR\b|Rs\.?\b)", description, re.I)
            )

            if is_amount_continuation:
                merge_amounts(
                    pending["amounts"], [description] + amounts
                )
            else:
                previous_number = pending["row"]
                columns = pending["columns"]
                save_row()
                pending = make_row(
                previous_number, description, amounts, columns
                )
                pending_number_is_provisional = True
        elif description.startswith("(Per Statement)"):
            pass

        elif not pending["name"].strip():
            pending["name"] = description

        elif pending["name"].rstrip().endswith(":"):
            pending["name"] += " " + description

        elif (
            pending["name"].count("(") > pending["name"].count(")")
            and not description.startswith("(")
        ):
            pending["name"] += " " + description

        else:
            prefix_parts.append(description)

        pending["in_rupees"] |= bool(
            re.search(r"\b(Rs|LKR)\b", description)
        )

    save_row()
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
    seen_rows = {}

    for row in fee_rows(chunk):
        row_number = row["row"]
        seen_rows[row_number] = seen_rows.get(row_number, 0) + 1
        suffix = (
            f"-{seen_rows[row_number]}"
            if seen_rows[row_number] > 1
            else ""
        )
        fee = SB[
            f"fee-{document_id}-p{chunk.get('page') or 0}-r{row_number}{suffix}"
        ]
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
        if (
            row["in_rupees"]
            and "%" not in row["name"]
            and len(numbers) == 1
            and None not in numbers
        ):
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
