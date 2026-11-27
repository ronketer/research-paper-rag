"""Build the Chroma index from a folder of PDFs.

Used at Docker image build time so the API ships with a ready, reproducible
index (and the embedding model already downloaded into the cache).

Example:
    uv run python -m paper_qa.ingest --papers-dir papers --chunker naive --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from paper_qa.bootstrap import create_rag_service
from paper_qa.config.settings import CHROMA_PERSIST_DIR

CHUNKERS = ("naive", "section_aware")


def build_index(
    papers_dir: Path,
    chunker: str = "naive",
    reset: bool = False,
) -> dict[str, int]:
    """Ingest every PDF in papers_dir. Returns chunk counts per paper title."""

    pdfs = sorted(papers_dir.glob("*.pdf"))

    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {papers_dir}")

    service = create_rag_service()

    if reset:
        for title in service.list_papers():
            service.delete_paper(title)

    counts: dict[str, int] = {}

    for pdf in pdfs:
        result = service.ingest_document(
            file_path=str(pdf),
            chunking_strategy=chunker,
        )
        counts[result.paper_title] = result.chunk_count

    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers-dir", type=Path, default=Path("papers"))
    parser.add_argument("--chunker", choices=CHUNKERS, default="naive")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete all existing papers from the index first.",
    )
    args = parser.parse_args(argv)

    counts = build_index(args.papers_dir, args.chunker, args.reset)

    print(f"Index at {CHROMA_PERSIST_DIR} ({args.chunker} chunker):")
    for title, count in counts.items():
        print(f"  {title}: {count} chunks")

    return 0


if __name__ == "__main__":
    sys.exit(main())
