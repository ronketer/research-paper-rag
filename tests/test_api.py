"""Tests for the FastAPI app. run_query and warm-up are mocked: no models,
no Chroma, no LLM calls."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from paper_qa import api

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}


@pytest.fixture
def client(mocker, monkeypatch):
    monkeypatch.setenv(api.API_KEY_ENV, API_KEY)
    warm_up = mocker.patch.object(api, "warm_up")

    # Entering the context runs the lifespan (startup/shutdown).
    with TestClient(api.app) as test_client:
        test_client.warm_up = warm_up
        yield test_client


@pytest.fixture
def mock_run_query(mocker):
    return mocker.patch.object(
        api,
        "run_query",
        return_value=SimpleNamespace(
            answer="DPR uses in-batch negatives [p. 5].",
            sources=[
                {
                    "paper": "Dpr Karpukhin 2020",
                    "page": 5,
                    "section": "Unknown",
                    "text": "Evidence",
                }
            ],
            source_heading="Paper: Dpr Karpukhin 2020",
        ),
    )


def test_startup_runs_warm_up(client):
    client.warm_up.assert_called_once_with()


def test_startup_fails_without_api_key(mocker, monkeypatch):
    monkeypatch.delenv(api.API_KEY_ENV, raising=False)
    warm_up = mocker.patch.object(api, "warm_up")

    with pytest.raises(RuntimeError, match=api.API_KEY_ENV):
        with TestClient(api.app):
            pass

    warm_up.assert_not_called()


def test_health_needs_no_key_and_touches_nothing(client, mocker):
    get_vectorstore = mocker.patch.object(api, "get_vectorstore")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    get_vectorstore.assert_not_called()


def test_query_returns_answer_and_sources(client, mock_run_query):
    response = client.post(
        "/query",
        json={"question": "  Why in-batch negatives?  ", "papers": ["Dpr Karpukhin 2020"]},
        headers=AUTH,
    )

    assert response.status_code == 200
    mock_run_query.assert_called_once_with(
        question="Why in-batch negatives?",
        selected_papers=["Dpr Karpukhin 2020"],
    )
    body = response.json()
    assert body["answer"] == "DPR uses in-batch negatives [p. 5]."
    assert body["sources"][0]["page"] == 5
    assert body["source_heading"] == "Paper: Dpr Karpukhin 2020"


def test_query_defaults_to_automatic_routing(client, mock_run_query):
    client.post("/query", json={"question": "What is RAG?"}, headers=AUTH)

    mock_run_query.assert_called_once_with(
        question="What is RAG?",
        selected_papers=[],
    )


@pytest.mark.parametrize(
    "headers",
    [{}, {"X-API-Key": "wrong"}],
    ids=["missing", "wrong"],
)
def test_query_rejects_bad_key(client, mock_run_query, headers):
    response = client.post("/query", json={"question": "Hi"}, headers=headers)

    assert response.status_code == 401
    mock_run_query.assert_not_called()


def test_query_returns_503_if_key_removed_at_runtime(
    client, mock_run_query, monkeypatch
):
    monkeypatch.delenv(api.API_KEY_ENV)

    response = client.post("/query", json={"question": "Hi"}, headers=AUTH)

    assert response.status_code == 503
    mock_run_query.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "Hi", "papers": ["A", "B", "C"]},
    ],
    ids=["missing", "empty", "blank", "too-long", "three-papers"],
)
def test_query_validates_input(client, mock_run_query, body):
    response = client.post("/query", json=body, headers=AUTH)

    assert response.status_code == 422
    mock_run_query.assert_not_called()


def test_query_hides_internal_errors(client, mocker):
    mocker.patch.object(
        api,
        "run_query",
        side_effect=RuntimeError("provider said: secret detail"),
    )

    response = client.post("/query", json={"question": "Hi"}, headers=AUTH)

    assert response.status_code == 502
    assert "secret detail" not in response.text
