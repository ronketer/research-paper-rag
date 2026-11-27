"""Tests for the index build script (no embeddings, no Chroma)."""

from types import SimpleNamespace

import pytest

from paper_qa import ingest


def test_build_index_resets_and_ingests_every_pdf(mocker, tmp_path):
    (tmp_path / "b.pdf").write_bytes(b"")
    (tmp_path / "a.pdf").write_bytes(b"")

    service = mocker.Mock()
    service.list_papers.return_value = ["Old Paper"]
    service.ingest_document.side_effect = [
        SimpleNamespace(paper_title="A", chunk_count=3),
        SimpleNamespace(paper_title="B", chunk_count=5),
    ]
    mocker.patch.object(ingest, "create_rag_service", return_value=service)

    counts = ingest.build_index(tmp_path, chunker="naive", reset=True)

    service.delete_paper.assert_called_once_with("Old Paper")
    assert [c.kwargs for c in service.ingest_document.call_args_list] == [
        {"file_path": str(tmp_path / "a.pdf"), "chunking_strategy": "naive"},
        {"file_path": str(tmp_path / "b.pdf"), "chunking_strategy": "naive"},
    ]
    assert counts == {"A": 3, "B": 5}


def test_build_index_without_reset_keeps_existing(mocker, tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"")
    service = mocker.Mock()
    service.ingest_document.return_value = SimpleNamespace(
        paper_title="A", chunk_count=1
    )
    mocker.patch.object(ingest, "create_rag_service", return_value=service)

    ingest.build_index(tmp_path)

    service.delete_paper.assert_not_called()


def test_build_index_fails_on_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest.build_index(tmp_path)
