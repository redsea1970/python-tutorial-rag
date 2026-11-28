import json

from bs4 import BeautifulSoup

from src import chunker


def test_section_blocks_skips_headings_and_nested_sections():
    html = """
    <section>
        <h2>Section title</h2>
        <p>First paragraph with enough text to be preserved.</p>
        <section>
            <p>Nested section text must be skipped.</p>
        </section>
        <p>Second paragraph with enough text to be preserved.</p>
    </section>
    """

    soup = BeautifulSoup(html, "lxml")
    section = soup.find("section")

    result = chunker.section_blocks(section)

    assert len(result) == 2
    assert "First paragraph" in result[0]
    assert "Second paragraph" in result[1]
    assert all("Nested section" not in block for block in result)


def test_section_blocks_ignores_empty_elements():
    html = """
    <section>
        <p> </p>
        <div></div>
        <p>Useful paragraph with enough text.</p>
    </section>
    """

    soup = BeautifulSoup(html, "lxml")

    result = chunker.section_blocks(soup.find("section"))

    assert len(result) == 1
    assert "Useful paragraph" in result[0]


def test_chunks_from_file_processes_nested_sections(tmp_path):
    html = """
    <html>
      <head><title>1. Python Tutorial</title></head>
      <body>
        <div class="body">
          <section id="intro">
            <h1>1. Introduction</h1>
            <p>
              Python is an interpreted programming language with
              many useful features for developers.
            </p>
            <section id="details">
              <h2>1.1. Language Features</h2>
              <p>
                Python supports modules, exceptions, dynamic typing,
                high-level data structures and classes.
              </p>
            </section>
          </section>
        </div>
      </body>
    </html>
    """

    path = tmp_path / "tutorial.html"
    path.write_text(html, encoding="utf-8")

    result = chunker.chunks_from_file(path)

    assert len(result) == 2

    parent = result[0]
    child = result[1]

    assert parent["section_title"] == "Introduction"
    assert parent["anchor"] == "intro"
    assert parent["url"].endswith("#intro")

    assert child["section_title"] == "Introduction > Language Features"
    assert child["anchor"] == "details"
    assert child["url"].endswith("#details")

    assert parent["page_title"] == "Python Tutorial"


def test_chunks_from_file_uses_heading_id_when_section_has_no_id(tmp_path):
    html = """
    <html>
      <head><title>Python Tutorial</title></head>
      <body>
        <div class="body">
          <section>
            <h1 id="heading-anchor">Introduction</h1>
            <p>
              This paragraph contains enough information to create
              a valid documentation chunk for testing purposes.
            </p>
          </section>
        </div>
      </body>
    </html>
    """

    path = tmp_path / "intro.html"
    path.write_text(html, encoding="utf-8")

    result = chunker.chunks_from_file(path)

    assert len(result) == 1
    assert result[0]["anchor"] == "heading-anchor"
    assert result[0]["url"].endswith("#heading-anchor")


def test_chunks_from_file_skips_sections_without_headings(tmp_path):
    html = """
    <html>
      <head><title>Python Tutorial</title></head>
      <body>
        <div class="body">
          <section>
            <p>This text belongs to a section without a heading.</p>
          </section>
        </div>
      </body>
    </html>
    """

    path = tmp_path / "intro.html"
    path.write_text(html, encoding="utf-8")

    assert chunker.chunks_from_file(path) == []


def test_chunks_from_file_skips_short_chunks(tmp_path):
    html = """
    <html>
      <head><title>Python Tutorial</title></head>
      <body>
        <div class="body">
          <section id="short">
            <h1>Short Section</h1>
            <p>Tiny text.</p>
          </section>
        </div>
      </body>
    </html>
    """

    path = tmp_path / "short.html"
    path.write_text(html, encoding="utf-8")

    assert chunker.chunks_from_file(path) == []


def test_main_skips_index_and_writes_jsonl(monkeypatch, tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    for name in ("index.html", "a.html", "b.html"):
        (raw_dir / name).write_text("<html></html>", encoding="utf-8")

    output = tmp_path / "chunks.jsonl"

    calls = []

    def fake_chunks_from_file(path):
        calls.append(path.name)
        return [
            {
                "text": f"Content from {path.name}",
                "section_title": path.stem,
            }
        ]

    monkeypatch.setattr(chunker, "RAW_DIR", raw_dir)
    monkeypatch.setattr(chunker, "OUT", output)
    monkeypatch.setattr(chunker, "chunks_from_file", fake_chunks_from_file)

    chunker.main()

    assert calls == ["a.html", "b.html"]

    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]

    assert len(records) == 2
    assert records[0]["id"] == 0
    assert records[1]["id"] == 1
    assert records[0]["text"] == "Content from a.html"
    assert records[1]["text"] == "Content from b.html"