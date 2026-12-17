"""Tests for the knowledge graph (R3), with a small made-up register and chunks.

The rows and amounts below are invented test data in the same shape as our
real People's Bank tariff (DOC-006) and CBSL regulation (DOC-022).
"""

from pathlib import Path

from rdflib import OWL, RDF

from serendib_assistant.kg.build import SB, build_graph, fee_rows
from serendib_assistant.kg.query import make_knowledge_graph_query
from serendib_assistant.validation import validate_answer_node

ONTOLOGY = Path(__file__).resolve().parents[1] / "data/kg/ontology.ttl"

ROWS = [
    {"document_id": "DOC-006", "institution": "People's Bank",
     "publisher": "People's Bank", "document_title": "Credit Card Tariff Structure",
     "source_url": "https://example.org/tariff.pdf", "category": "credit_card",
     "publication_date": "", "effective_date": "", "approval_status": "approved"},
    {"document_id": "DOC-022", "institution": "Central Bank of Sri Lanka",
     "publisher": "Central Bank of Sri Lanka",
     "document_title": "Financial Consumer Protection Regulations No. 01 of 2023",
     "source_url": "https://example.org/fcp.pdf", "category": "regulation",
     "publication_date": "2023-08-09", "effective_date": "",
     "approval_status": "approved"},
    {"document_id": "DOC-002", "institution": "DFCC Bank", "publisher": "DFCC",
     "document_title": "Tariff", "source_url": "https://example.org/x.pdf",
     "category": "credit_card", "approval_status": "pending"},
]

TABLE = (
    "No | Description | Classic | Gold | Platinum\n"
    "8 | Card Replacement Fee Rs. | 750 | 750 | 750\n"
    "9 | PIN Replacement Fee Rs. | 200 | 200 | 200\n"
    "10 | Late Payment Fee | 2% | 2% | 2%"
)
CHUNKS = [
    {
        "chunk_id": "DOC-006-p1-c002",
        "document_id": "DOC-006",
        "page": 1,
        "content_type": "table",
        "text": TABLE,
    },
    {
        "chunk_id": "DOC-002-p1-c001",
        "document_id": "DOC-002",
        "page": 1,
        "content_type": "table",
        "text": "9 | PIN Fee Rs. | 300 | 300",
    },
    {
        "chunk_id": "DOC-006-p1-c001",
        "document_id": "DOC-006",
        "page": 1,
        "content_type": "text",
        "text": "PEOPLE'S BANK CREDIT CARD TARIFF STRUCTURE",
    },
]


def graph():
    return build_graph(ROWS, CHUNKS, ONTOLOGY)


def test_fee_rows_reads_header_and_amounts():
    rows = fee_rows(CHUNKS[0])
    assert [r["row"] for r in rows] == [8, 9, 10]
    assert rows[1]["name"] == "PIN Replacement Fee"
    assert rows[1]["columns"] == ["Classic", "Gold", "Platinum"]


def test_ontology_meets_r3_minimums():
    g = graph()
    assert len(set(g.subjects(RDF.type, OWL.Class))) >= 8
    assert len(set(g.subjects(RDF.type, OWL.ObjectProperty))) >= 6


def test_only_approved_documents_go_in():
    g = graph()
    assert (SB["DOC-006"], RDF.type, SB.Document) in g
    assert (SB["DOC-022"], RDF.type, SB.Regulation) in g
    assert (SB["DOC-002"], None, None) not in g


def test_same_amount_everywhere_becomes_one_number():
    g = graph()
    fee = SB["fee-DOC-006-p1-r9"]
    assert str(g.value(fee, SB.amountLKR)) == "200"
    assert "Gold: 200" in str(g.value(fee, SB.amountText))
    assert g.value(SB["fee-DOC-006-p1-r10"], SB.amountLKR) is None  # 2% is no LKR


def test_fee_question_returns_cited_fact():
    query = make_knowledge_graph_query(graph())
    result = query("What is the PIN replacement fee for a People's Bank credit card?")
    first = result["evidence"][0]
    assert first["id"] == "kg-fee-DOC-006-p1-r9"
    assert "(LKR 200)" in first["text"] and first["page"] == 1
    assert result["citations"][0]["evidence_id"] == first["id"]
    assert "SELECT" in result["sparql"]


def test_products_and_rules_templates():
    query = make_knowledge_graph_query(graph())
    products = query("Which products does People's Bank offer?")
    assert "Credit Card Tariff Structure" in products["evidence"][0]["text"]
    rules = query("Which regulations has the Central Bank published?")
    assert "2023-08-09" in rules["evidence"][0]["text"]


def test_unknown_question_returns_nothing():
    query = make_knowledge_graph_query(graph())
    assert query("What is the weather in Kandy?")["evidence"] == []


def test_graph_fact_passes_the_answer_validator():
    result = make_knowledge_graph_query(graph())("PIN replacement fee?")
    evidence, citation = result["evidence"][0], result["citations"][0]
    state = {
        "answer": "The PIN replacement fee is Rs. 200.",
        "claims": [{"text": "The PIN replacement fee is Rs. 200.",
                    "evidence_ids": [evidence["id"]],
                    "citation_ids": [citation["id"]]}],
        "evidence": result["evidence"],
        "citations": result["citations"],
    }
    assert validate_answer_node(state)["validation_passed"] is True
