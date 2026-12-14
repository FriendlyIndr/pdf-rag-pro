import pytest
from app.chunking import chunk_pages

def test_chunks_keep_page_metadata():
    chunks = chunk_pages([(3, "a" * 25), (4, "b" * 10)])
    assert chunks
    assert {chunk["page_number"] for chunk in chunks} == {3, 4}

def test_empty_pages_return_no_chunks():
    assert chunk_pages([(1, "   ")]) == []

def test_overlap_must_be_smaller_than_chunk_size(monkeypatch):
    import app.chunking as chunking
    monkeypatch.setattr(chunking, "CHUNK_SIZE", 10)
    monkeypatch.setattr(chunking, "CHUNK_OVERLAP", 10)
    with pytest.raises(ValueError):
        chunk_pages([(1, "some text")])
