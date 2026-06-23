from groundedrag.ingest.chunk import chunk_document, passages_from_record


def test_short_document_is_one_chunk():
    assert chunk_document("a few words here", chunk_size=120, overlap=30) == ["a few words here"]


def test_long_document_splits_with_overlap():
    words = [f"w{i}" for i in range(300)]
    chunks = chunk_document(" ".join(words), chunk_size=100, overlap=20)
    assert len(chunks) > 1
    # Consecutive chunks must share `overlap` tokens so a boundary-straddling fact
    # survives whole inside at least one chunk.
    first_tail = chunks[0].split()[-20:]
    second_head = chunks[1].split()[:20]
    assert first_tail == second_head


def test_no_trailing_duplicate_chunk():
    # A document whose length is an exact multiple of the step must not emit an empty or
    # duplicated tail window.
    words = [f"w{i}" for i in range(160)]
    chunks = chunk_document(" ".join(words), chunk_size=100, overlap=20)
    assert all(c.strip() for c in chunks)
    assert chunks[-1].split()[-1] == "w159"


def test_invalid_overlap_rejected():
    import pytest

    with pytest.raises(ValueError):
        chunk_document("x y z", chunk_size=2, overlap=2)


def test_passage_ids_are_deterministic():
    rec = {"doc_id": "d1", "title": "T", "text": " ".join(f"w{i}" for i in range(250))}
    a = [p.passage_id for p in passages_from_record(rec, chunk_size=100, overlap=20)]
    b = [p.passage_id for p in passages_from_record(rec, chunk_size=100, overlap=20)]
    assert a == b == ["d1::0", "d1::1", "d1::2"]
