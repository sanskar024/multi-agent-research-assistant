import json
import sys

import pytest

from app.rag.document_loader import SUPPORTED_LOCAL_FORMATS, load_document
from app.utils.exceptions import DocumentProcessingError


def test_notebook_sources(tmp_path):
    assert {".ipynb", ".epub"} <= set(SUPPORTED_LOCAL_FORMATS)
    path = tmp_path / "example.ipynb"
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "source": "# Title"},
                    {"cell_type": "raw", "source": "ignored"},
                    {
                        "cell_type": "code",
                        "source": ["x = 1\\n", "print(x)"],
                        "outputs": [{"data": {"image/png": "base64"}}],
                    },
                ]
            }
        )
    )
    docs = load_document(path, privacy_mode=True)
    assert [doc.page_content for doc in docs] == ["# Title", "x = 1\\nprint(x)"]
    assert docs[1].metadata["cell_index"] == 2
    assert docs[1].metadata["format"] == ".ipynb"


def test_epub_missing_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ebooklib", None)
    path = tmp_path / "book.epub"
    path.touch()
    with pytest.raises(DocumentProcessingError, match="pip install ebooklib"):
        load_document(path, privacy_mode=True)


def test_epub_reading_order(tmp_path):
    epub = pytest.importorskip("ebooklib.epub")
    pytest.importorskip("bs4")
    book = epub.EpubBook()
    book.set_title("Test")
    chapters = []
    for title in ("Last", "First"):
        chapter = epub.EpubHtml(title=title, file_name=f"{title}.xhtml")
        chapter.content = f"<p><strong>{title}</strong> chapter</p>"
        book.add_item(chapter)
        chapters.append(chapter)
    book.add_item(epub.EpubNcx())
    book.spine = chapters[::-1]
    path = tmp_path / "book.epub"
    epub.write_epub(str(path), book)
    docs = load_document(path, privacy_mode=True)
    assert [doc.page_content for doc in docs] == ["First chapter", "Last chapter"]
