"""Read both workbook sheets; preserve raw rows and add source provenance."""
import logging
import zipfile
from pathlib import Path

import pandas as pd

SHEETS = ("Year 2009-2010", "Year 2010-2011")
COLUMNS = ("Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
           "Customer ID", "Country")
log = logging.getLogger(__name__)


def convert(source, output, sheets=SHEETS):
    source, output = Path(source), Path(output)
    archive = None
    workbook = None
    try:
        if source.suffix.lower() == ".zip":
            archive = zipfile.ZipFile(source)
            names = [n for n in archive.namelist() if n.lower().endswith(".xlsx")]
            if len(names) != 1:
                raise ValueError("Expected exactly one xlsx in archive")
            workbook = archive.open(names[0])
        else:
            workbook = source.open("rb")
        frames = []
        counts = {}
        with pd.ExcelFile(workbook, engine="openpyxl") as excel:
            if set(excel.sheet_names) != set(sheets):
                raise ValueError(f"Unexpected workbook sheets: {excel.sheet_names}")
            for sheet in sheets:
                frame = pd.read_excel(excel, sheet_name=sheet,
                                      dtype={"Invoice": "string", "StockCode": "string"})
                if set(frame.columns) != set(COLUMNS):
                    raise ValueError(f"Unexpected columns in {sheet}: {list(frame.columns)}")
                for column in ("Description", "Country"):
                    non_text = int(frame[column].map(
                        lambda value: pd.notna(value) and not isinstance(value, str)).sum())
                    if non_text:
                        log.warning("non_text_cells_preserved_as_strings", extra={"context": {
                            "sheet": sheet, "column": column, "cells": non_text}})
                    frame[column] = frame[column].astype("string")
                frame["Customer ID"] = pd.to_numeric(frame["Customer ID"], errors="raise").astype("Int64")
                frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="raise")
                frame["source_sheet"] = sheet
                frames.append(frame)
                counts[sheet] = len(frame)
                log.info("sheet_read", extra={"context": {"sheet": sheet, "rows": len(frame)}})
        data = pd.concat(frames, ignore_index=True)
        missing = int(data["Customer ID"].isna().sum())
        stats = {
            "rows_by_sheet": counts, "rows": len(data),
            "distinct_customers": int(data["Customer ID"].nunique()),
            "date_min": str(data["InvoiceDate"].min()),
            "date_max": str(data["InvoiceDate"].max()),
            "missing_customer_id": missing,
            "missing_customer_id_pct": missing / len(data) * 100 if len(data) else 0,
            "cancellations": int(data["Invoice"].str.upper().str.startswith("C").fillna(False).sum()),
        }
        if missing:
            log.warning("missing_customer_id_preserved", extra={"context": {"rows": missing}})
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_suffix(".parquet.tmp")
        try:
            data.to_parquet(partial, engine="pyarrow", index=False, coerce_timestamps="us")
            partial.replace(output)
        finally:
            partial.unlink(missing_ok=True)
        return stats
    finally:
        if workbook is not None:
            workbook.close()
        if archive is not None:
            archive.close()
