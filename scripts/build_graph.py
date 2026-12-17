"""Build the Serendib knowledge graph (R3) and save it as Turtle.

Run from the repository root, after ingest_documents.py:

    python scripts/build_graph.py

It reads the ontology (data/kg/ontology.ttl), the source register and the
chunks, and writes data/kg/serendib.ttl. Then it prints the numbers R3 asks
for: classes, relations and triples.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rdflib import OWL, RDF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serendib_assistant.kg.build import SB, build_graph  # noqa: E402


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--register", type=Path,
                        default=ROOT / "data/source_register/source_register.csv")
    parser.add_argument("--chunks", type=Path,
                        default=ROOT / "data/processed/chunks.jsonl")
    parser.add_argument("--ontology", type=Path, default=ROOT / "data/kg/ontology.ttl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/kg/serendib.ttl")
    args = parser.parse_args(argv)

    if not args.chunks.is_file():
        print(f"ERROR: {args.chunks} not found. Run scripts/ingest_documents.py first.")
        return 1

    graph = build_graph(read_rows(args.register), read_chunks(args.chunks),
                        args.ontology)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(args.output, format="turtle")

    classes = len(set(graph.subjects(RDF.type, OWL.Class)))
    relations = len(set(graph.subjects(RDF.type, OWL.ObjectProperty)))
    fees = len(set(graph.subjects(RDF.type, SB.Fee)))
    print(f"Classes: {classes} (R3 needs 8+)")
    print(f"Relations: {relations} (R3 needs 6+)")
    print(f"Fees found in tables: {fees}")
    print(f"Triples: {len(graph)} (R3 needs 150+)")
    print(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
