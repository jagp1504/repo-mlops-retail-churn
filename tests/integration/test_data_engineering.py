from datetime import datetime
from math import sqrt

import pytest

from retail_churn.features.build_features import build_features
from retail_churn.features.labels import attach_labels
from retail_churn.preprocessing.bronze import write_bronze
from retail_churn.preprocessing.silver import clean
from retail_churn.training.split import validate_cutoffs

RAW_SCHEMA = "Invoice string, StockCode string, Description string, Quantity string, " \
             "InvoiceDate string, Price string, `Customer ID` string, Country string, source_sheet string"
SCHEMA = "customer_id long, invoice_id string, stock_code string, quantity long, " \
         "invoice_date timestamp, unit_price double, country string"


def raw_row(**changes):
    values = dict(Invoice="1", StockCode="12345A", Description="item", Quantity="2",
                  InvoiceDate="2010-01-01 10:00:00", Price="3.0",
                  **{"Customer ID": "1"}, Country="United Kingdom", source_sheet="sheet1")
    values.update(changes)
    return tuple(values.values())


@pytest.mark.parametrize("changes,rule", [
    ({"Customer ID": None}, "missing_customer_id"),
    ({"Quantity": "oops"}, "invalid_types_or_required_fields"),
    ({"Quantity": "1.5"}, "invalid_types_or_required_fields"),
    ({"Customer ID": "1.5"}, "invalid_types_or_required_fields"),
    ({"InvoiceDate": "bad"}, "invalid_types_or_required_fields"),
    ({"Country": None}, "invalid_types_or_required_fields"),
    ({"Price": "NaN"}, "invalid_types_or_required_fields"),
    ({"Price": "Infinity"}, "invalid_types_or_required_fields"),
    ({"Price": "0"}, "nonpositive_price"),
    ({"Price": "-1"}, "nonpositive_price"),
    ({"StockCode": "POST"}, "non_product_stock_code"),
    ({"StockCode": "12345B"}, None),
    ({"Quantity": "0"}, "invalid_quantity_sign"),
    ({"Quantity": "-1"}, "invalid_quantity_sign"),
    ({"Invoice": "C1", "Quantity": "1"}, "invalid_quantity_sign"),
])
def test_each_cleaning_rule(spark, changes, rule):
    purchases, returns, audit = clean(spark.createDataFrame([raw_row(**changes)], RAW_SCHEMA))
    assert purchases.count() == (1 if rule is None else 0)
    assert returns.count() == 0
    if rule:
        assert next(item for item in audit["rules"] if item["rule"] == rule)["removed"] == 1


def test_cancellations_duplicates_and_outliers(spark):
    rows = [raw_row(), raw_row(source_sheet="sheet2"),
            raw_row(Invoice="C2", Quantity="-80995"), raw_row(Invoice="3", Quantity="80995")]
    purchases, returns, audit = clean(spark.createDataFrame(rows, RAW_SCHEMA))
    assert purchases.count() == 2
    assert returns.count() == 1
    assert audit["outlier_purchase_rows"] == audit["outlier_return_rows"] == 1
    assert next(r for r in audit["rules"] if r["rule"] == "exact_duplicates")["removed"] == 1
    assert next(r for r in audit["rules"] if r["rule"] == "cancellations_to_returns")["removed"] == 1
    assert returns.first().is_quantity_outlier
    assert audit["input_rows"] == sum(r["removed"] for r in audit["rules"]) + audit["purchase_rows"]


def test_bronze_preserves_original_columns_and_rows(spark, tmp_path):
    raw = spark.createDataFrame([raw_row(), raw_row()], RAW_SCHEMA)
    target = str(tmp_path / "bronze")
    write_bronze(raw, target, "abc")
    actual = spark.read.format("delta").load(target)
    assert actual.count() == 2
    assert set(raw.columns) <= set(actual.columns)
    assert actual.first().source_sha256 == "abc"
    assert actual.first().ingested_at is not None


def transactions(spark, extra=()):
    rows = [(1, "a", "P1", 2, datetime(2010, 1, 1), 10.0, "United Kingdom"),
            (1, "b", "P2", 1, datetime(2010, 1, 3), 5.0, "France"),
            (1, "b", "P3", 3, datetime(2010, 1, 3), 2.0, "France"),
            (1, "c", "P1", 1, datetime(2010, 1, 6), 4.0, "United Kingdom"),
            (2, "d", "P1", 1, datetime(2009, 1, 1), 3.0, "France")]
    return spark.createDataFrame([*rows, *extra], SCHEMA)


def test_every_feature_and_history_only(spark):
    purchases = transactions(spark)
    returns = spark.createDataFrame([(1, "C1", "P1", -2, datetime(2010, 1, 5), 10.0, "United Kingdom")], SCHEMA)
    row = build_features(purchases, returns, "2010-01-10").where("customer_id = 1").first()
    assert row.recency_days == 4
    assert row.tenure_days == 9
    for days in [30, 90, 180, 365]:
        assert row[f"frequency_{days}d"] == 3
        assert row[f"monetary_{days}d"] == pytest.approx(35.0)
    assert row.avg_basket_value == pytest.approx(35 / 3)
    assert row.distinct_products == 3
    assert row.mean_days_between_purchases == pytest.approx(2.5)
    assert row.std_days_between_purchases == pytest.approx(sqrt(0.5))
    assert row.return_ratio == pytest.approx(2 / 9)
    assert row.is_uk == 1
    assert row.monetary_previous_90d == 0
    assert row.monetary_trend_90d == 35
    assert row.frequency_lifetime == 3
    assert build_features(purchases, returns, "2010-01-10").where("customer_id = 2").count() == 0


def test_future_transaction_cannot_change_any_feature(spark):
    empty_returns = spark.createDataFrame([], SCHEMA)
    original = build_features(transactions(spark), empty_returns, "2010-01-10").orderBy("customer_id").collect()
    future = [(1, "future", "NEW", 9999, datetime(2010, 1, 11), 999.0, "France"),
              (3, "new_customer", "NEW", 1, datetime(2010, 1, 10), 1.0, "France")]
    future_returns = spark.createDataFrame([(1, "CF", "P1", -999, datetime(2010, 1, 11), 999.0, "France")], SCHEMA)
    changed = build_features(transactions(spark, future), future_returns, "2010-01-10").orderBy("customer_id").collect()
    assert changed == original


@pytest.mark.parametrize("days,expected", [(0, 0), (29, 0), (30, 1), (89, 1), (90, 2), (179, 2), (180, 3), (364, 3), (365, 4)])
def test_rolling_window_lower_boundary_is_inclusive(spark, days, expected):
    from datetime import timedelta
    cutoff = datetime(2010, 1, 10)
    # Day zero is excluded from history; exact lower boundary is included.
    purchase = spark.createDataFrame([(1, "a", "P", 1, cutoff - timedelta(days=days), 1.0, "France")], SCHEMA)
    returns = spark.createDataFrame([], SCHEMA)
    rows = build_features(purchase, returns, "2010-01-10").collect()
    if days == 0:
        assert rows == []
    else:
        row = rows[0]
        for window in [30, 90, 180, 365]:
            assert row[f"frequency_{window}d"] == int(days <= window)


def test_labels_boundaries_cohort_and_incomplete_horizon(spark):
    from pyspark.sql import functions as F
    history = transactions(spark).withColumn("invoice_date", F.when(F.col("customer_id") == 2,
        F.to_timestamp(F.lit("2010-01-01"))).otherwise(F.col("invoice_date")))
    features = build_features(history, spark.createDataFrame([], SCHEMA), "2010-01-10")
    future = [(1, "at_cutoff", "P", 1, datetime(2010, 1, 10), 1.0, "France"),
              (2, "at_end", "P", 1, datetime(2010, 4, 10), 1.0, "France")]
    labelled = attach_labels(features, transactions(spark, future), "2010-01-10", "2010-12-01", 90)
    assert {r.customer_id: r.churn for r in labelled.collect()} == {1: 0, 2: 1}
    assert attach_labels(features, transactions(spark), "2010-01-10", "2010-02-01", 90).count() == 0


def test_temporal_split_purges_overlapping_label_windows():
    valid = {"train": ["2011-01-01"], "validation": ["2011-05-01", "2011-06-01"], "test": ["2011-09-01"]}
    assert validate_cutoffs(valid, 90, "2011-12-09") == valid
    with pytest.raises(ValueError, match="overlap"):
        validate_cutoffs({**valid, "train": ["2011-03-01"]}, 90, "2011-12-09")
    assert validate_cutoffs({**valid, "test": ["2011-09-01", "2011-10-01"]}, 90, "2011-12-09")["test"] == ["2011-09-01"]


def test_active_population_excludes_old_customers_and_includes_364_days(spark):
    from datetime import timedelta
    cutoff = datetime(2011, 6, 1)
    rows = [(1, "old", "P", 1, cutoff - timedelta(days=366), 1.0, "France"),
            (2, "recent", "P", 1, cutoff - timedelta(days=364), 1.0, "France"),
            (3, "boundary", "P", 1, cutoff - timedelta(days=365), 1.0, "France")]
    purchases = spark.createDataFrame(rows, SCHEMA)
    returns = spark.createDataFrame([], SCHEMA)
    result = build_features(purchases, returns, "2011-06-01", active_window_days=365)
    assert {row.customer_id for row in result.collect()} == {2, 3}
    short = build_features(purchases, returns, "2011-06-01", active_window_days=30)
    assert short.count() == 0


def test_active_filter_preserves_older_history_of_active_customer(spark):
    from datetime import timedelta
    cutoff = datetime(2011, 6, 1)
    rows = [(1, "old", "P", 1, cutoff - timedelta(days=500), 1.0, "France"),
            (1, "recent", "P", 1, cutoff - timedelta(days=10), 1.0, "France")]
    purchases = spark.createDataFrame(rows, SCHEMA)
    returns = spark.createDataFrame([], SCHEMA)
    row = build_features(purchases, returns, "2011-06-01", active_window_days=365).first()
    assert row.tenure_days == 500
    assert row.frequency_lifetime == 2
    assert row.frequency_365d == 1
