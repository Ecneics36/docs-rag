from docs_rag.files import (
    FileQuery,
    describe_files,
    format_size,
    render_listing,
    render_overview,
    select,
)
from docs_rag.store import Document

ROOT = "/Users/me/Library/Mobile Documents/Docs"


def _doc(i, source, size=None, modified=None, pages=None, added="2026-12-09T07:00:00+00:00"):
    return Document(i, source, "sha", 1, added, size, modified, pages)


DOCS = [
    _doc(1, f"{ROOT}/Taxes/2024 return.pdf", 3_500_000, "2025-04-10T12:00:00+00:00", 42),
    _doc(2, f"{ROOT}/Taxes/receipts.docx", 80_000, "2025-03-01T12:00:00+00:00"),
    _doc(3, f"{ROOT}/Work/Offer Letter.PDF", 120_000, "2024-07-17T12:00:00+00:00", 3),
    _doc(4, f"{ROOT}/notes.markdown", 900, "2026-11-30T12:00:00+00:00"),
    _doc(5, f"{ROOT}/Work/old/legacy.pdf", None, None, 7),
    _doc(6, "upload.txt", 12),
    _doc(7, "https://example.com/article", 4_096),
]


def _files():
    return describe_files(DOCS)


def _names(listing):
    return [f.name for f in listing.items]


def _q(**kwargs):
    return FileQuery(about_files=True, **kwargs)


def test_describe_files_derives_name_folder_and_type():
    root, files = _files()
    assert root == ROOT
    assert [(f.name, f.folder, f.type) for f in files] == [
        ("2024 return.pdf", "Taxes", "pdf"),
        ("receipts.docx", "Taxes", "docx"),
        ("Offer Letter.PDF", "Work", "pdf"),
        ("notes.markdown", "", "md"),
        ("legacy.pdf", "Work/old", "pdf"),
        ("upload.txt", "", "txt"),
        ("https://example.com/article", "", "html"),
    ]
    assert describe_files([]) == ("", [])


def test_largest_and_smallest_put_unknown_sizes_last():
    _, files = _files()
    largest = select(files, _q(sort_by="size", descending=True, limit=3))
    assert _names(largest) == ["2024 return.pdf", "Offer Letter.PDF", "receipts.docx"]
    assert (largest.matches, largest.unknown_sizes) == (7, 1)
    assert largest.total_size == 3_500_000 + 80_000 + 120_000 + 900 + 12 + 4_096

    smallest = select(files, _q(sort_by="size", limit=50))
    assert _names(smallest)[0] == "upload.txt" and _names(smallest)[-1] == "legacy.pdf"


def test_filters_by_type_name_and_folder_case_insensitively():
    _, files = _files()
    pdfs = select(files, _q(file_type="pdf"))
    assert pdfs.matches == 3 and _names(pdfs) == [
        "2024 return.pdf",
        "legacy.pdf",
        "Offer Letter.PDF",
    ]
    assert _names(select(files, _q(folder_contains="work"))) == ["legacy.pdf", "Offer Letter.PDF"]
    assert _names(select(files, _q(name_contains="OFFER"))) == ["Offer Letter.PDF"]
    assert select(files, _q(name_contains="nothing like this")).matches == 0


def test_sort_by_modified_and_pages():
    _, files = _files()
    newest = select(files, _q(sort_by="modified", descending=True, limit=2))
    assert _names(newest) == ["notes.markdown", "2024 return.pdf"]
    longest = select(files, _q(sort_by="pages", descending=True, limit=2))
    assert _names(longest) == ["2024 return.pdf", "legacy.pdf"]


def test_query_tolerates_sloppy_model_output():
    q = FileQuery.model_validate(
        {"about_files": True, "name_contains": "  ", "folder_contains": "", "limit": 9999}
    )
    assert (q.name_contains, q.folder_contains, q.limit) == (None, None, 50)
    assert FileQuery.model_validate({"about_files": True, "limit": -3}).limit == 1
    assert FileQuery.model_validate({"about_files": False}).sort_by == "name"


def test_format_size():
    assert [format_size(n) for n in (None, 0, 1023, 1024, 1_500_000, 5 * 1024**3)] == [
        "size unknown",
        "0 bytes",
        "1023 bytes",
        "1.0 KB",
        "1.4 MB",
        "5.0 GB",
    ]


def test_overview_states_exact_counts_and_what_is_unknown():
    text = render_overview(*_files())
    assert "The library has 7 files: 3 pdf, 1 docx, 1 md, 1 txt, 1 html." in text
    assert "3.5 MB in total (not counting 1 whose size is not recorded)." in text
    assert f"relative to {ROOT}" in text
    largest = text[text.index("Largest files:") : text.index("Most recently modified:")]
    assert (
        "- 2024 return.pdf | folder: Taxes | pdf | 3.3 MB | modified 2025-04-10 | 42 pages"
        in largest
    )
    assert "legacy.pdf" not in largest  # unknown size is never presented as a ranking


def test_listing_says_how_many_match_and_how_many_are_shown():
    _, files = _files()
    text = render_listing(
        select(files, _q(file_type="pdf", sort_by="size", descending=True, limit=2))
    )
    assert text.startswith("File lookup (type pdf): 3 files match, 3.5 MB in total (not counting 1")
    assert "The first 2 listed, sorted by size, descending:" in text
    assert text.count("\n- ") == 2

    everything = render_listing(select(files, _q(folder_contains="Taxes", limit=50)))
    assert 'folder containing "Taxes"' in everything and "All 2 listed" in everything

    none = render_listing(select(files, _q(name_contains="zzz")))
    assert none == 'File lookup (name containing "zzz"): 0 files match, 0 bytes in total.'
