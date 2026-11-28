from bs4 import BeautifulSoup

from src.chunker import (
    clean_title,
    clean_text,
    page_url,
    split_blocks,
    split_long_block,
)


def test_clean_title_removes_section_number():
    assert clean_title("2.3.1. Defining Functions ¶") == "Defining Functions"


def test_clean_title_normalizes_whitespace():
    assert clean_title("  Python   Tutorial  ") == "Python Tutorial"


def test_page_url_uses_python_tutorial_base():
    assert page_url("introduction.html") == (
        "https://docs.python.org/3/tutorial/introduction.html"
    )


def test_clean_text_removes_navigation_and_scripts():
    html = """
    <div>
        <p>Useful text</p>
        <a class="headerlink">¶</a>
        <div class="related">Navigation</div>
        <script>unwanted_script()</script>
    </div>
    """
    result = clean_text(BeautifulSoup(html, "lxml"))

    assert "Useful text" in result
    assert "Navigation" not in result
    assert "unwanted_script" not in result
    assert "¶" not in result


def test_clean_text_preserves_code_blocks():
    html = "<div><p>Example:</p><pre>print('hello')</pre></div>"

    result = clean_text(BeautifulSoup(html, "lxml"))

    assert "Example:" in result
    assert "print('hello')" in result


def test_split_long_block_keeps_short_block_unchanged():
    assert split_long_block("Short text", max_size=20) == ["Short text"]


def test_split_long_block_respects_max_size_for_text():
    text = "First sentence. Second sentence. Third sentence."
    parts = split_long_block(text, max_size=20)

    assert len(parts) > 1
    assert all(len(part) <= 20 for part in parts)


def test_split_long_block_preserves_code_lines():
    block = "line one\nline two\nline three"
    parts = split_long_block(block, max_size=12)

    assert len(parts) > 1
    assert "\n".join(parts) == block
    assert all(len(part) <= 12 for part in parts)


def test_split_blocks_returns_chunks():
    blocks = ["A" * 500, "B" * 500, "C" * 500]

    chunks = split_blocks(blocks)

    assert len(chunks) >= 2
    assert all(len(chunk) <= 1500 for chunk in chunks)
def test_split_long_block_splits_oversized_sentence():
    from src.chunker import split_long_block

    sentence = "A" * 25

    parts = split_long_block(sentence, max_size=10)

    assert parts == ["A" * 10, "A" * 10, "A" * 5]


def test_split_blocks_flushes_chunk_when_max_size_exceeded(monkeypatch):
    import src.chunker as chunker

    monkeypatch.setattr(chunker, "MAX_SIZE", 10)
    monkeypatch.setattr(chunker, "TARGET_SIZE", 100)

    chunks = chunker.split_blocks(["A" * 8, "B" * 8])

    assert chunks == ["A" * 8, "B" * 8]