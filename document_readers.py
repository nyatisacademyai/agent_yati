"""Yield a source location and plain text for each document section."""

import codecs
from contextlib import closing
from html.parser import HTMLParser
from xml.etree import ElementTree
from zipfile import ZipFile


def read_text(path):
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    yield "document text", data.decode(encoding)


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = None

    def handle_starttag(self, tag, attrs):
        if self.hidden is None and tag in {"script", "style", "template"}:
            self.hidden = tag

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None

    def handle_data(self, data):
        if self.hidden is None:
            self.parts.append(data)


def read_html(path):
    parser = VisibleText()
    _, text = next(read_text(path))
    parser.feed(text)
    parser.close()
    yield "HTML text", " ".join(parser.parts)


def read_pdf(path):
    from pypdfium2 import PdfDocument

    with closing(PdfDocument(str(path))) as pdf:
        for number, page in enumerate(pdf, start=1):
            with closing(page), closing(page.get_textpage()) as text_page:
                text = text_page.get_text_bounded()
            yield f"PDF page {number}", text


def read_word(path):
    from docx import Document
    from docx.table import Table

    parts = []
    for block in Document(path).iter_inner_content():
        if isinstance(block, Table):
            parts.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
        else:
            parts.append(block.text)
    yield "document body", "\n".join(parts)


def read_slides(path):
    from pptx import Presentation

    for number, slide in enumerate(Presentation(path).slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text)
            elif shape.has_table:
                parts.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)
        yield f"slide {number}", "\n".join(parts)


def read_workbook(path):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            rows = (
                " | ".join("" if value is None else str(value) for value in row)
                for row in sheet.iter_rows(values_only=True)
                if any(value is not None for value in row)
            )
            yield f"sheet \"{sheet.title}\"", "\n".join(rows)
    finally:
        workbook.close()


def read_opendocument(path):
    namespaces = {
        "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
        "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
        "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
        "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    }
    with ZipFile(path) as archive, archive.open("content.xml") as content:
        body = ElementTree.parse(content).getroot().find("office:body", namespaces)
    if body is None:
        raise ValueError("Missing OpenDocument body")

    def paragraphs(section):
        tags = {f"{{{namespaces['text']}}}p", f"{{{namespaces['text']}}}h"}
        return "\n".join("".join(element.itertext()) for element in section.iter() if element.tag in tags)

    suffix = path.suffix.lower()
    if suffix == ".odp":
        for number, slide in enumerate(body.findall("office:presentation/draw:page", namespaces), start=1):
            yield f"slide {number}", paragraphs(slide)
    elif suffix == ".ods":
        name_key = f"{{{namespaces['table']}}}name"
        for number, sheet in enumerate(body.findall("office:spreadsheet/table:table", namespaces), start=1):
            yield f'sheet "{sheet.get(name_key, str(number))}"', paragraphs(sheet)
    else:
        yield "document body", paragraphs(body)


READERS = {
    ".pdf": read_pdf,
    ".docx": read_word,
    ".pptx": read_slides,
    ".xlsx": read_workbook,
    ".html": read_html,
    ".htm": read_html,
    **dict.fromkeys((".odt", ".odp", ".ods"), read_opendocument),
    **dict.fromkeys((".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".log"), read_text),
}
