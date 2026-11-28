from pathlib import Path

import pytest

import parser


class FakeResponse:
    def __init__(self, text="HTML"):
        self.text = text

    def raise_for_status(self):
        return None


class FakeClient:
    def __init__(self, response=None):
        self.response = response or FakeResponse()
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


def test_fetch_returns_html():
    client = FakeClient(FakeResponse("<html>Python</html>"))

    result = parser.fetch(client, "https://example.com")

    assert result == "<html>Python</html>"
    assert client.calls[0][1]["timeout"] == 30
    assert client.calls[0][1]["follow_redirects"] is True


def test_fetch_propagates_http_error():
    class ErrorResponse:
        text = ""

        def raise_for_status(self):
            raise RuntimeError("HTTP error")

    with pytest.raises(RuntimeError, match="HTTP error"):
        parser.fetch(FakeClient(ErrorResponse()), "https://example.com")


def test_save_raw_adds_html_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(parser, "RAW_DIR", tmp_path)

    parser.save_raw("https://example.com/tutorial/page", "<html>Test</html>")

    assert (tmp_path / "page.html").read_text(encoding="utf-8") == (
        "<html>Test</html>"
    )


def test_save_raw_uses_domain_for_root_url(tmp_path, monkeypatch):
    monkeypatch.setattr(parser, "RAW_DIR", tmp_path)

    parser.save_raw("https://example.com/", "<html>Index</html>")

    assert (tmp_path / "example.com.html").exists()


def test_main_crawls_internal_links(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(parser, "RAW_DIR", tmp_path)
    monkeypatch.setattr(parser.time, "sleep", lambda _: None)

    pages = {
        parser.urljoin(parser.BASE, parser.START): (
            '<div class="related">'
            '<a href="intro.html">Intro</a>'
            '<a href="#section">Anchor</a>'
            '<a href="https://external.com/page">External</a>'
            '<a>Missing href</a>'
            "</div>"
        ),
        parser.urljoin(parser.BASE, "intro.html"): (
            "<html><body>Introduction</body></html>"
        ),
    }

    calls = []

    def fake_fetch(client, url):
        calls.append(url)
        return pages[url]

    monkeypatch.setattr(parser, "fetch", fake_fetch)

    parser.main()

    assert len(calls) == 2
    assert (tmp_path / "index.html").exists()
    assert (tmp_path / "intro.html").exists()
    assert "Total pages: 2" in capsys.readouterr().out


def test_main_skips_failed_page(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(parser, "RAW_DIR", tmp_path)
    monkeypatch.setattr(parser.time, "sleep", lambda _: None)

    def fake_fetch(client, url):
        raise RuntimeError("Connection failed")

    monkeypatch.setattr(parser, "fetch", fake_fetch)

    parser.main()

    output = capsys.readouterr().out

    assert "SKIP" in output
    assert "Total pages: 1" in output