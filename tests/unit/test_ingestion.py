import hashlib
import json
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from retail_churn.ingestion.download import download
from retail_churn.ingestion.excel_to_parquet import convert


def response(body):
    result = Mock()
    result.iter_content.return_value = [body]
    return result


def test_existing_valid_zip_skips_http(tmp_path):
    target = tmp_path / "raw.zip"
    target.write_bytes(b"valid")
    http = Mock()
    digest = hashlib.sha256(b"valid").hexdigest()
    download("https://example.test/data", target, digest, session=http)
    http.get.assert_not_called()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["sha256"] == digest
    assert manifest["size"] == 5
    assert manifest["downloaded_at"] is None
    assert manifest["verified_at"]


def test_http_download(tmp_path):
    http = Mock()
    http.get.return_value = response(b"valid")
    target = tmp_path / "raw.zip"
    download("https://example.test/data", target, hashlib.sha256(b"valid").hexdigest(),
             session=http)
    assert target.read_bytes() == b"valid"
    assert json.loads((tmp_path / "manifest.json").read_text())["downloaded_at"]


def test_checksum_mismatch_errors_without_publishing(tmp_path):
    http = Mock()
    http.get.return_value = response(b"corrupt")
    target = tmp_path / "raw.zip"
    with pytest.raises(ValueError, match="checksum"):
        download("https://example.test/data", target, "0" * 64, session=http)
    assert not target.exists()
    assert not (tmp_path / "manifest.json").exists()
    assert not list(tmp_path.glob("*.part"))


def test_retry_exponential_backoff(tmp_path):
    http = Mock()
    http.get.side_effect = [requests.Timeout(), requests.ConnectionError(), response(b"ok")]
    sleep = Mock()
    download("https://example.test/data", tmp_path / "raw.zip",
             hashlib.sha256(b"ok").hexdigest(), session=http, sleep=sleep, backoff=0.5)
    assert http.get.call_count == 3
    assert [c.args[0] for c in sleep.call_args_list] == [0.5, 1.0]


def test_retry_exhaustion(tmp_path):
    http = Mock()
    http.get.side_effect = requests.Timeout()
    with pytest.raises(requests.Timeout):
        download("https://example.test/data", tmp_path / "raw.zip", "0" * 64,
                 session=http, sleep=Mock(), attempts=2)
    assert http.get.call_count == 2


def test_invalid_existing_checksum_is_error(tmp_path):
    target = tmp_path / "raw.zip"
    target.write_bytes(b"bad")
    http = Mock()
    with pytest.raises(ValueError, match="checksum"):
        download("https://example.test/data", target, "0" * 64, session=http)
    http.get.assert_not_called()


def test_both_sheets_and_nullable_customer(tmp_path):
    source = tmp_path / "tiny.xlsx"
    frame = pd.DataFrame({"Invoice": ["001", "C002"], "StockCode": ["010", "X"],
                          "Description": ["a", "b"], "Quantity": [2, -1],
                          "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
                          "Price": [1.5, 2.0], "Customer ID": [123.0, None], "Country": ["UK", "UK"]})
    with pd.ExcelWriter(source) as writer:
        frame.to_excel(writer, sheet_name="Year 2009-2010", index=False)
        frame.iloc[:1].to_excel(writer, sheet_name="Year 2010-2011", index=False)
    output = tmp_path / "transactions.parquet"
    stats = convert(source, output)
    actual = pd.read_parquet(output)
    assert stats["rows"] == 3
    assert stats["rows_by_sheet"] == {"Year 2009-2010": 2, "Year 2010-2011": 1}
    assert stats["distinct_customers"] == 1
    assert stats["missing_customer_id"] == 1
    assert stats["cancellations"] == 1
    assert str(actual["Customer ID"].dtype) == "Int64"
    assert actual["Invoice"].tolist() == ["001", "C002", "001"]
    assert actual["StockCode"].tolist() == ["010", "X", "010"]
    assert actual["source_sheet"].nunique() == 2


def test_parquet_timestamp_compatible_with_spark(tmp_path):
    import pyarrow.parquet as pq

    source = tmp_path / "tiny.xlsx"
    frame = pd.DataFrame({"Invoice": ["1"], "StockCode": ["X"], "Description": ["a"],
                          "Quantity": [1], "InvoiceDate": pd.to_datetime(["2010-01-01"]),
                          "Price": [1.0], "Customer ID": [123.0], "Country": ["UK"]})
    with pd.ExcelWriter(source) as writer:
        for name in ["Year 2009-2010", "Year 2010-2011"]:
            frame.to_excel(writer, sheet_name=name, index=False)
    output = tmp_path / "transactions.parquet"
    convert(source, output)
    assert pq.read_schema(output).field("InvoiceDate").type.unit == "us"


def test_zip_rejects_ambiguous_workbooks(tmp_path):
    import zipfile

    source = tmp_path / "ambiguous.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("a.xlsx", b"a")
        archive.writestr("b.xlsx", b"b")
    with pytest.raises(ValueError, match="exactly one"):
        convert(source, tmp_path / "out.parquet")


def test_mixed_description_cells_preserved_as_text(tmp_path):
    source = tmp_path / "mixed.xlsx"
    frame = pd.DataFrame({"Invoice": ["1", "2"], "StockCode": ["X", "Y"],
                          "Description": [123, "item"], "Quantity": [1, 2],
                          "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
                          "Price": [1.0, 2.0], "Customer ID": [123.0, None],
                          "Country": ["UK", "UK"]})
    with pd.ExcelWriter(source) as writer:
        for name in ["Year 2009-2010", "Year 2010-2011"]:
            frame.to_excel(writer, sheet_name=name, index=False)
    output = tmp_path / "transactions.parquet"
    convert(source, output)
    assert pd.read_parquet(output)["Description"].tolist() == ["123", "item", "123", "item"]
