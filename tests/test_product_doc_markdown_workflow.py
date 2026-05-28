from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from docx import Document

from agent.product_doc_agent.document_loader import DocumentLoader, markdown_table, read_shared_strings, read_sheet_rows
from agent.product_doc_agent.workflow import backfill_source_locations, render_blocks


class ProductDocMarkdownWorkflowTest(unittest.TestCase):
    def test_docx_table_preserves_duplicate_and_blank_cells(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "table.docx"
            document = Document()
            table = document.add_table(rows=2, cols=3)
            table.rows[0].cells[0].text = "套餐"
            table.rows[0].cells[1].text = "套餐"
            table.rows[0].cells[2].text = "价格"
            table.rows[1].cells[0].text = "基础版"
            table.rows[1].cells[1].text = ""
            table.rows[1].cells[2].text = "688元"
            document.save(path)

            loaded = DocumentLoader().load(path)
            table_block = next(block for block in loaded.blocks if block.block_type == "table")

            self.assertEqual(table_block.metadata["cells"][0], ["套餐", "套餐", "价格"])
            self.assertEqual(table_block.metadata["cells"][1], ["基础版", "", "688元"])
            self.assertIn("| 套餐 | 套餐 | 价格 |", table_block.metadata["table_markdown"])
            self.assertIn("| --- | --- | --- |", table_block.metadata["table_markdown"])

    def test_xlsx_rows_are_aligned_and_merged_cells_forward_filled(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "merged.xlsx"
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("xl/sharedStrings.xml", SHARED_STRINGS_XML)
                zf.writestr("xl/worksheets/sheet1.xml", SHEET_XML)

            with zipfile.ZipFile(path) as zf:
                rows = read_sheet_rows(zf, "xl/worksheets/sheet1.xml", read_shared_strings(zf))

            self.assertEqual(rows[0]["cells"], ["套餐资费", "套餐资费", ""])
            self.assertEqual(rows[1]["cells"], ["名称", "", "价格"])
            self.assertEqual(rows[2]["cells"], ["基础版", "", "688元"])

    def test_render_blocks_outputs_markdown_not_repr(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "table.docx"
            document = Document()
            table = document.add_table(rows=2, cols=2)
            table.rows[0].cells[0].text = "名称"
            table.rows[0].cells[1].text = "价格"
            table.rows[1].cells[0].text = "基础版"
            table.rows[1].cells[1].text = "688元"
            document.save(path)

            loaded = DocumentLoader().load(path)
            context = render_blocks(loaded.blocks, max_chars=10000)

            self.assertIn("<!-- table:t_000 -->", context)
            self.assertIn("| 名称 | 价格 |", context)
            self.assertNotIn("'source_location'", context)

    def test_source_location_backfill_uses_fuzzy_evidence_matching(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "table.docx"
            document = Document()
            table = document.add_table(rows=2, cols=2)
            table.rows[0].cells[0].text = "名称"
            table.rows[0].cells[1].text = "价格"
            table.rows[1].cells[0].text = "基础版"
            table.rows[1].cells[1].text = "688元/月"
            document.save(path)

            loaded = DocumentLoader().load(path)
            product_document = {
                "base_package": {
                    "packages": [
                        {
                            "source_evidence": "基础版 688元 月",
                            "source_location": {},
                        }
                    ]
                }
            }

            issues = backfill_source_locations(product_document, loaded.blocks)
            location = product_document["base_package"]["packages"][0]["source_location"]

            self.assertEqual(issues, [])
            self.assertEqual(location["table_index"], 0)
            self.assertEqual(location["row_index"], 1)


SHARED_STRINGS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <si><t>套餐资费</t></si>
  <si><t>名称</t></si>
  <si><t>价格</t></si>
  <si><t>基础版</t></si>
  <si><t>688元</t></si>
</sst>
"""

SHEET_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c></row>
    <row r="2"><c r="A2" t="s"><v>1</v></c><c r="C2" t="s"><v>2</v></c></row>
    <row r="3"><c r="A3" t="s"><v>3</v></c><c r="C3" t="s"><v>4</v></c></row>
  </sheetData>
  <mergeCells count="1"><mergeCell ref="A1:B1"/></mergeCells>
</worksheet>
"""


if __name__ == "__main__":
    unittest.main()
