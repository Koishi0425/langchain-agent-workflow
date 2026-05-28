from __future__ import annotations

import asyncio
import hashlib
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


SUPPORTED_FILE_TYPES = {"txt", "docx", "xlsx", "pdf"}
PENDING_FILE_TYPES = {"doc", "xls", "jpg", "jpeg", "png"}


@dataclass(frozen=True)
class DocumentBlock:
    block_id: str
    block_type: str
    text: str
    source_location: dict[str, Any]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LoadedDocument:
    document_id: str
    source_path: str
    filename: str
    source_file_type: str
    source_file_hash: str
    modified_at: str
    blocks: list[DocumentBlock]
    warnings: list[str]

    def to_context(self, *, max_chars: int = 60000) -> str:
        parts: list[str] = []
        total = 0
        for block in self.blocks:
            rendered = render_block_for_markdown_context(block)
            if total + len(rendered) > max_chars:
                remaining = max_chars - total
                if remaining > 120:
                    parts.append(rendered[: remaining - 60].rstrip())
                parts.append("<!-- block:context_truncated -->\n文档内容较长，后续块已被截断。需要完整抽取时请提高 max_context_chars 或分批抽取。")
                break
            parts.append(rendered)
            total += len(rendered)
        return "\n".join(parts)


class DocumentLoader:
    """Load business documents into location-aware text blocks for LLM extraction."""

    async def load_async(self, file_path: str | Path) -> LoadedDocument:
        """Load a document without blocking the async workflow event loop."""
        return await asyncio.to_thread(self.load, file_path)

    def load(self, file_path: str | Path) -> LoadedDocument:
        path = Path(file_path).resolve()
        file_type = path.suffix.lower().lstrip(".")
        file_hash = sha256_file(path)
        stat = path.stat()
        warnings: list[str] = []

        if file_type == "txt":
            blocks = self._load_txt(path)
        elif file_type == "docx":
            blocks = self._load_docx(path)
        elif file_type == "xlsx":
            blocks = self._load_xlsx(path)
        elif file_type == "pdf":
            blocks = self._load_pdf(path)
        elif file_type in PENDING_FILE_TYPES:
            warnings.append(f"{file_type} 深度解析暂未启用，后续可接 OCR 或格式转换。")
            blocks = []
        else:
            warnings.append(f"不支持的文件类型：{file_type}")
            blocks = []

        document_id = build_document_id(path, file_hash)
        return LoadedDocument(
            document_id=document_id,
            source_path=str(path),
            filename=path.name,
            source_file_type=file_type,
            source_file_hash=file_hash,
            modified_at=datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            blocks=blocks,
            warnings=warnings,
        )

    def _load_txt(self, path: Path) -> list[DocumentBlock]:
        raw = path.read_bytes()
        text = decode_text(raw)
        lines = [clean(line) for line in text.splitlines() if clean(line)]
        return [
                    DocumentBlock(
                        block_id=f"txt_line_{index:04d}",
                        block_type="text_line",
                        text=line,
                        source_location={"path": str(path), "paragraph_index": index},
                        metadata={"markdown": line, "source_anchor": f"block:txt_line_{index:04d}"},
                    )
            for index, line in enumerate(lines)
        ]

    def _load_docx(self, path: Path) -> list[DocumentBlock]:
        document = Document(str(path))
        blocks: list[DocumentBlock] = []
        paragraph_index = 0
        table_index = 0

        for body_index, element in enumerate(iter_document_blocks(document)):
            if isinstance(element, Paragraph):
                text = clean(element.text)
                if not text:
                    paragraph_index += 1
                    continue
                blocks.append(
                    DocumentBlock(
                        block_id=f"p_{paragraph_index:04d}",
                        block_type="paragraph",
                        text=text,
                        source_location={
                            "path": str(path),
                            "paragraph_index": paragraph_index,
                            "body_index": body_index,
                        },
                        metadata={"markdown": text, "source_anchor": f"block:p_{paragraph_index:04d}"},
                    )
                )
                paragraph_index += 1
            elif isinstance(element, Table):
                rows = [[clean(cell.text) for cell in row.cells] for row in element.rows]
                rows = rectangularize(rows)
                if not any(any(cell for cell in row) for row in rows):
                    table_index += 1
                    continue
                table_markdown = markdown_table(rows)
                block_id = f"t_{table_index:03d}"
                blocks.append(
                    DocumentBlock(
                        block_id=block_id,
                        block_type="table",
                        text=table_text(rows),
                        source_location={
                            "path": str(path),
                            "table_index": table_index,
                            "body_index": body_index,
                        },
                        metadata={
                            "cells": rows,
                            "rows": [
                                {
                                    "row_index": row_index,
                                    "cells": row,
                                    "source_location": {
                                        "path": str(path),
                                        "table_index": table_index,
                                        "row_index": row_index,
                                        "body_index": body_index,
                                    },
                                }
                                for row_index, row in enumerate(rows)
                            ],
                            "markdown": table_markdown,
                            "table_markdown": table_markdown,
                            "source_anchor": f"table:{block_id}",
                            "merged_cell_strategy": "forward_fill",
                        },
                    )
                )
                table_index += 1
        return blocks

    def _load_xlsx(self, path: Path) -> list[DocumentBlock]:
        blocks: list[DocumentBlock] = []
        with zipfile.ZipFile(path) as zf:
            shared_strings = read_shared_strings(zf)
            for sheet_index, sheet_path in enumerate(sorted(name for name in zf.namelist() if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"))):
                sheet_name = Path(sheet_path).stem
                rows = read_sheet_rows(zf, sheet_path, shared_strings)
                if not rows:
                    continue
                matrix = [row["cells"] for row in rows]
                table_markdown = markdown_table(matrix)
                block_id = f"{sheet_name}_table_{sheet_index:03d}"
                blocks.append(
                    DocumentBlock(
                        block_id=block_id,
                        block_type="sheet_table",
                        text=table_text(matrix),
                        source_location={"path": str(path), "sheet_name": sheet_name},
                        metadata={
                            "cells": matrix,
                            "rows": [
                                {
                                    "row_index": row["row_index"],
                                    "cells": row["cells"],
                                    "source_location": {
                                        "path": str(path),
                                        "sheet_name": sheet_name,
                                        "row_index": row["row_index"],
                                    },
                                }
                                for row in rows
                            ],
                            "markdown": table_markdown,
                            "table_markdown": table_markdown,
                            "source_anchor": f"table:{block_id}",
                            "merged_cell_strategy": "forward_fill",
                        },
                    )
                )
        return blocks

    def _load_pdf(self, path: Path) -> list[DocumentBlock]:
        try:
            import fitz
        except ModuleNotFoundError as exc:
            raise RuntimeError("PDF 解析需要安装 PyMuPDF；只处理 docx/xlsx/txt 时不再需要提前加载该依赖。") from exc

        blocks: list[DocumentBlock] = []
        with fitz.open(path) as document:
            for page_index, page in enumerate(document):
                text = clean(page.get_text("text"))
                if not text:
                    continue
                blocks.append(
                    DocumentBlock(
                        block_id=f"pdf_page_{page_index + 1:04d}",
                        block_type="pdf_page",
                        text=text,
                        source_location={"path": str(path), "page": page_index + 1},
                        metadata={"markdown": text, "source_anchor": f"block:pdf_page_{page_index + 1:04d}"},
                    )
                )
        return blocks


def build_document_id(path: Path, file_hash: str) -> str:
    key = f"{path.resolve()}|{file_hash}".encode("utf-8", errors="ignore")
    return "doc_" + hashlib.sha1(key).hexdigest()[:12]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def clean(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "").replace("\u3000", " ")).strip()
    return normalize_spaced_chinese_label(text)


def normalize_spaced_chinese_label(text: str) -> str:
    """Repair labels such as '*企 业 规 模' without joining normal phrases."""
    if len(text) > 30:
        return text
    cjk_space_count = len(re.findall(r"[\u4e00-\u9fff]\s+(?=[\u4e00-\u9fff])", text))
    if cjk_space_count < 2:
        return text
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)


def iter_document_blocks(document: Document) -> list[Paragraph | Table]:
    """Yield top-level paragraphs and tables in the order they appear in a docx body."""
    body = document.element.body
    blocks: list[Paragraph | Table] = []
    paragraph_map = {paragraph._p: paragraph for paragraph in document.paragraphs}
    table_map = {table._tbl: table for table in document.tables}
    for child in body.iterchildren():
        if child in paragraph_map:
            blocks.append(paragraph_map[child])
        elif child in table_map:
            blocks.append(table_map[child])
    return blocks


def read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    values: list[str] = []
    for item in root.findall(f".//{ns}si"):
        texts = [node.text or "" for node in item.findall(f".//{ns}t")]
        values.append("".join(texts))
    return values


def read_sheet_rows(zf: zipfile.ZipFile, sheet_path: str, shared_strings: list[str]) -> list[dict[str, Any]]:
    root = ET.fromstring(zf.read(sheet_path))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    row_values: dict[int, dict[int, str]] = {}
    max_column = 0
    for row in root.findall(f".//{ns}sheetData/{ns}row"):
        row_index = int(row.attrib.get("r", "0"))
        values: dict[int, str] = {}
        for cell in row.findall(f"{ns}c"):
            column_index = column_index_from_cell_ref(cell.attrib.get("r", ""))
            if column_index is None:
                column_index = len(values)
            values[column_index] = clean(cell_value(cell, shared_strings, ns))
            max_column = max(max_column, column_index + 1)
        if values:
            row_values[row_index] = values

    apply_merged_cells(root, row_values, ns)
    for values in row_values.values():
        if values:
            max_column = max(max_column, max(values) + 1)

    rows: list[dict[str, Any]] = []
    for row_index in sorted(row_values):
        cells = [row_values[row_index].get(column_index, "") for column_index in range(max_column)]
        if any(cells):
            rows.append({"row_index": row_index, "cells": cells})
    return rows


def cell_value(cell: ET.Element, shared_strings: list[str], ns: str) -> str:
    cell_type = cell.attrib.get("t")
    value = cell.find(f"{ns}v")
    inline = cell.find(f"{ns}is/{ns}t")
    if inline is not None:
        return inline.text or ""
    if value is None:
        return ""
    raw = value.text or ""
    if cell_type == "s":
        try:
            return shared_strings[int(raw)]
        except (ValueError, IndexError):
            return raw
    return raw


def apply_merged_cells(root: ET.Element, row_values: dict[int, dict[int, str]], ns: str) -> None:
    for merge_cell in root.findall(f".//{ns}mergeCells/{ns}mergeCell"):
        ref = merge_cell.attrib.get("ref", "")
        bounds = merged_range_bounds(ref)
        if bounds is None:
            continue
        start_row, start_column, end_row, end_column = bounds
        value = row_values.get(start_row, {}).get(start_column, "")
        for row_index in range(start_row, end_row + 1):
            row = row_values.setdefault(row_index, {})
            for column_index in range(start_column, end_column + 1):
                row[column_index] = value


def merged_range_bounds(value: str) -> tuple[int, int, int, int] | None:
    if ":" not in value:
        return None
    start, end = value.split(":", 1)
    start_position = cell_ref_position(start)
    end_position = cell_ref_position(end)
    if start_position is None or end_position is None:
        return None
    start_row, start_column = start_position
    end_row, end_column = end_position
    return start_row, start_column, end_row, end_column


def cell_ref_position(value: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"([A-Za-z]+)(\d+)", value)
    if not match:
        return None
    return int(match.group(2)), column_letters_to_index(match.group(1))


def column_index_from_cell_ref(value: str) -> int | None:
    position = cell_ref_position(value)
    if position is None:
        return None
    return position[1]


def column_letters_to_index(value: str) -> int:
    index = 0
    for char in value.upper():
        index = index * 26 + ord(char) - ord("A") + 1
    return index - 1


def rectangularize(rows: list[list[str]]) -> list[list[str]]:
    width = max((len(row) for row in rows), default=0)
    return [row + [""] * (width - len(row)) for row in rows]


def markdown_table(rows: list[list[str]]) -> str:
    rows = rectangularize(rows)
    if not rows:
        return ""
    header = rows[0]
    divider = ["---"] * len(header)
    rendered_rows = [render_markdown_row(header), render_markdown_row(divider)]
    rendered_rows.extend(render_markdown_row(row) for row in rows[1:])
    return "\n".join(rendered_rows)


def table_text(rows: list[list[str]]) -> str:
    return "\n".join(" | ".join(row) for row in rows)


def render_markdown_row(cells: list[str]) -> str:
    return "| " + " | ".join(escape_markdown_cell(cell) for cell in cells) + " |"


def escape_markdown_cell(value: Any) -> str:
    text = clean(value)
    return text.replace("|", "\\|")


def render_block_for_markdown_context(block: DocumentBlock) -> str:
    markdown = str(block.metadata.get("markdown") or block.text)
    anchor = str(block.metadata.get("source_anchor") or f"block:{block.block_id}")
    return f"<!-- {anchor} -->\n{markdown}"
