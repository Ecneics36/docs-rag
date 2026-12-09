import pytest

from docs_rag.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("Hello there.\n\nSecond paragraph.", 200, 40) == [
        "Hello there.\n\nSecond paragraph."
    ]


def test_blank_text_yields_nothing():
    assert chunk_text("  \n\n \t ", 200, 40) == []


@pytest.mark.parametrize("size,overlap", [(100, 0), (100, 30), (250, 60), (1000, 150)])
def test_chunks_never_exceed_size_and_cover_every_word(size, overlap):
    paragraphs = [
        " ".join(f"p{p}s{s}w{w}" for w in range(12)) + "." for p in range(15) for s in range(3)
    ]
    text = "\n\n".join(paragraphs) + "\n\n" + "x" * (size * 2 + 17)
    chunks = chunk_text(text, size, overlap)

    assert all(0 < len(c) <= size for c in chunks)
    joined = " ".join(chunks)
    for paragraph in paragraphs:
        for word in paragraph.split():
            assert word in joined
    assert sum(c.count("x") for c in chunks) >= size * 2 + 17


def test_consecutive_chunks_overlap():
    sentences = [f"Sentence number {i} is here." for i in range(40)]
    chunks = chunk_text("\n\n".join(sentences), 200, 60)
    assert len(chunks) > 2
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert after.split("\n\n")[0] in before


def test_no_overlap_means_no_repeats():
    sentences = [f"Sentence number {i} is here." for i in range(40)]
    chunks = chunk_text("\n\n".join(sentences), 200, 0)
    assert "\n\n".join(chunks) == "\n\n".join(sentences)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_rejects_bad_parameters(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", size, overlap)
