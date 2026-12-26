from pathlib import Path

import pytest

from hallucination_detector.loaders import load_document


def test_load_text_document(tmp_path: Path):
    source = tmp_path / "source.md"
    source.write_text("# Heading\n\nA useful fact.", encoding="utf-8")
    assert "A useful fact." in load_document(source)


def test_missing_document_has_clear_error(tmp_path: Path):
    with pytest.raises(ValueError, match="File does not exist"):
        load_document(tmp_path / "missing.txt")


def test_unsupported_document_type_has_clear_error(tmp_path: Path):
    source = tmp_path / "source.xyz"
    source.write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported source type"):
        load_document(source)
