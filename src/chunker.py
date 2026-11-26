import json
import re
from pathlib import Path

from bs4 import BeautifulSoup, Tag

BASE = "https://docs.python.org/3/tutorial/"
RAW_DIR = Path("data/raw")
OUT = Path("data/chunks.jsonl")

TARGET_SIZE = 800
MAX_SIZE = 1500


def page_url(name):
    return BASE + name


def clean_title(text):
    text = text.replace("¶", "").strip()
    text = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", text)
    return " ".join(text.split())


def clean_text(node):
    clone = BeautifulSoup(str(node), "lxml")
    root = clone.body or clone

    for sel in [
        "div.related",
        "div.sphinxsidebar",
        "div.footer",
        "a.headerlink",
        "script",
        "style",
    ]:
        for x in root.select(sel):
            x.decompose()

    code_blocks = []

    for pre in root.select("pre"):
        code = pre.get_text()
        marker = f"CODEBLOCKPLACEHOLDER{len(code_blocks)}"
        code_blocks.append((marker, code))
        pre.replace_with(marker)

    text = " ".join(root.get_text(" ").split())

    for marker, code in code_blocks:
        text = text.replace(marker, "\n" + code + "\n")

    return text


def section_blocks(section):
    blocks = []

    for child in section.children:
        if not isinstance(child, Tag):
            continue

        if child.name == "section":
            continue

        if child.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            continue

        text = clean_text(child)

        if text:
            blocks.append(text)

    return blocks


def split_long_block(block, max_size=MAX_SIZE):
    if len(block) <= max_size:
        return [block]

    # Не разрываем блоки кода по предложениям.
    if "\n" in block:
        lines = block.splitlines()
        parts = []
        current = []

        for line in lines:
            candidate = "\n".join(current + [line])

            if current and len(candidate) > max_size:
                parts.append("\n".join(current))
                current = [line]
            else:
                current.append(line)

        if current:
            parts.append("\n".join(current))

        return parts

    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_size:
            if current:
                parts.append(current)
                current = ""

            for i in range(0, len(sentence), max_size):
                parts.append(sentence[i : i + max_size])
            continue

        candidate = f"{current} {sentence}".strip()

        if current and len(candidate) > max_size:
            parts.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        parts.append(current)

    return parts


def split_blocks(blocks):
    chunks = []
    current = []

    for block in blocks:
        parts = split_long_block(block)

        for part in parts:
            candidate = " ".join(current + [part])

            if current and len(candidate) > MAX_SIZE:
                chunks.append(" ".join(current))
                current = []

            current.append(part)

            if len(" ".join(current)) >= TARGET_SIZE:
                chunks.append(" ".join(current))
                current = []

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunks_from_file(path):
    html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    body = soup.find("div", {"class": "body"}) or soup
    url = page_url(path.name)

    title = clean_title(
        soup.title.get_text(" ", strip=True) if soup.title else path.stem
    )

    result = []

    def process_section(section, parent_title=""):
        heading = section.find(
            ["h1", "h2", "h3", "h4", "h5", "h6"],
            recursive=False,
        )

        if heading is None:
            return

        anchor = section.get("id") or heading.get("id") or ""
        section_title = clean_title(heading.get_text(" ", strip=True))

        full_title = (
            f"{parent_title} > {section_title}" if parent_title else section_title
        )

        blocks = section_blocks(section)

        for text in split_blocks(blocks):
            if len(text) < 40:
                continue

            result.append(
                {
                    "text": text,
                    "url": url + (("#" + anchor) if anchor else ""),
                    "anchor": anchor,
                    "section_title": full_title,
                    "page_title": title,
                }
            )

        for child in section.find_all("section", recursive=False):
            process_section(child, full_title)

    for section in body.find_all("section", recursive=False):
        process_section(section)

    return result


def main():
    all_chunks = []

    for path in sorted(RAW_DIR.glob("*.html")):
        if path.name == "index.html":
            continue

        chunks = chunks_from_file(path)
        all_chunks.extend(chunks)
        print(path.name, len(chunks))

    with OUT.open("w", encoding="utf-8") as f:
        for i, chunk in enumerate(all_chunks):
            chunk["id"] = i
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("Total chunks:", len(all_chunks))


if __name__ == "__main__":
    main()
