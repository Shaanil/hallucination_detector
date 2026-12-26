import json

from hallucination_detector.cli import main


def test_cli_verify_json(capsys):
    exit_code = main([
        "verify",
        "--source",
        "fixtures/sample_source.txt",
        "--answer",
        "fixtures/sample_answer.txt",
        "--mode",
        "mock",
        "--json",
    ])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "mock"


def test_cli_human_output_includes_evidence(capsys):
    exit_code = main([
        "verify",
        "--source",
        "fixtures/sample_source.txt",
        "--answer",
        "fixtures/sample_answer.txt",
        "--mode",
        "mock",
    ])
    assert exit_code == 0
    assert "evidence" in capsys.readouterr().out


def test_cli_invalid_path_returns_error(capsys):
    exit_code = main(["verify", "--source", "missing.txt", "--answer", "missing.txt"])
    assert exit_code == 2
    assert "does not exist" in capsys.readouterr().err


def test_cli_reports_missing_optional_embeddings_cleanly(capsys, monkeypatch):
    def fail_backend(*args, **kwargs):
        raise RuntimeError("embedding dependency missing")

    monkeypatch.setattr(
        "hallucination_detector.verifier.SentenceTransformerBackend",
        fail_backend,
    )
    exit_code = main([
        "verify",
        "--source",
        "fixtures/sample_source.txt",
        "--answer",
        "fixtures/sample_answer.txt",
        "--retrieval",
        "semantic",
    ])
    assert exit_code == 2
    assert "embedding dependency missing" in capsys.readouterr().err
