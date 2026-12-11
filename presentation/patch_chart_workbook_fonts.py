#!/usr/bin/env python3
"""Set the declared presentation font in embedded chart workbooks."""

from __future__ import annotations

import io
import sys
import tempfile
import zipfile
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Font


SOURCES = {
    "package.xlsx": "Source: docs/assets/report/dataset_statistics.json",
    "package2.xlsx": "Source: docs/assets/report/dataset_statistics.json",
    "package3.xlsx": "Source: docs/assets/report/cross_validation_summary.json",
    "package4.xlsx": "Source: docs/assets/evaluation/holdout_evaluation.json",
    "package5.xlsx": "Source: docs/assets/evaluation/evaluation_diagnostics.json",
    "package6.xlsx": "Source: docs/assets/evaluation/confusion_pairs.csv",
}


def patch_workbook(data: bytes, font_name: str, source: str) -> bytes:
    workbook = load_workbook(io.BytesIO(data))
    for style in workbook._named_styles:
        style.font = Font(name=font_name, size=11)
    for sheet in workbook.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None:
                    cell.font = Font(name=font_name, size=11)
        source_cell = sheet.cell(row=sheet.max_row + 2, column=1, value=source)
        source_cell.font = Font(name=font_name, size=9, italic=True, color="666666")
    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


def main() -> None:
    pptx_path = Path(sys.argv[1]).resolve()
    font_name = sys.argv[2]
    with tempfile.NamedTemporaryFile(dir=pptx_path.parent, suffix=".pptx", delete=False) as temp:
        temp_path = Path(temp.name)

    with zipfile.ZipFile(pptx_path, "r") as source_zip, zipfile.ZipFile(
        temp_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as target_zip:
        for item in source_zip.infolist():
            payload = source_zip.read(item.filename)
            if item.filename.startswith("ppt/slides/charts/embeddings/") and item.filename.endswith(".xlsx"):
                payload = patch_workbook(payload, font_name, SOURCES[Path(item.filename).name])
            target_zip.writestr(item, payload)

    temp_path.replace(pptx_path)


if __name__ == "__main__":
    main()
