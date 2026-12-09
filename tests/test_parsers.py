import pytest

from docs_rag.parsers import ParseError, parse, suffix_for_content_type
from samples import make_docx, make_pdf


def test_text_and_markdown():
    assert parse("notes.txt", "héllo".encode())[0].text == "héllo"
    assert parse("NOTES.MD", b"\xef\xbb\xbf# Title")[0].text == "# Title"


def test_pdf_pages_carry_their_page_number():
    sections = parse("report.pdf", make_pdf(["Alpha on page one", "Beta on page two"]))
    assert [(s.location, s.text.strip()) for s in sections] == [
        ("page 1", "Alpha on page one"),
        ("page 2", "Beta on page two"),
    ]


def test_docx_paragraphs_and_tables():
    data = make_docx(["First paragraph.", "Second one."], table=[["SKU", "Qty"], ["A-1", "7"]])
    text = parse("memo.docx", data)[0].text
    assert "First paragraph." in text and "Second one." in text
    assert "SKU | Qty" in text and "A-1 | 7" in text


def test_html_drops_scripts_and_navigation():
    html = b"""<html><head><title>T</title><style>p{color:red}</style></head>
    <body><nav>Home | About</nav><h1>Heading</h1><p>Body text.</p>
    <script>alert('x')</script></body></html>"""
    text = parse("page.html", html)[0].text
    assert "Heading" in text and "Body text." in text
    assert "alert" not in text and "color:red" not in text and "About" not in text


def test_explicit_suffix_overrides_name():
    assert "Hi" in parse("https://example.com/page", b"<p>Hi</p>", ".html")[0].text


@pytest.mark.parametrize(
    "name,data",
    [
        ("photo.png", b"\x89PNG"),
        ("noext", b"text"),
        ("empty.txt", b"   \n"),
        ("broken.pdf", b"this is not a pdf"),
        ("broken.docx", b"this is not a docx"),
        ("blank.pdf", make_pdf([""])),
    ],
)
def test_unreadable_documents_raise_parse_error(name, data):
    with pytest.raises(ParseError):
        parse(name, data)


def test_content_type_mapping():
    assert suffix_for_content_type("text/html; charset=utf-8") == ".html"
    assert suffix_for_content_type("application/pdf") == ".pdf"
    assert suffix_for_content_type("image/png") is None
    assert suffix_for_content_type(None) is None
