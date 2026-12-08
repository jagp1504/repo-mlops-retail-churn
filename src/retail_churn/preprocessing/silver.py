"""Classify every row exactly once; retain valid cancellations separately."""
import logging

from pyspark.sql import Window
from pyspark.sql import functions as F

log = logging.getLogger(__name__)
RULES = ["missing_customer_id", "invalid_types_or_required_fields", "nonpositive_price",
         "non_product_stock_code", "invalid_quantity_sign", "exact_duplicates",
         "cancellations_to_returns"]
BUSINESS_COLUMNS = ["invoice_id", "stock_code", "description", "quantity", "invoice_date",
                    "unit_price", "customer_id", "country"]


def clean(raw, outlier_quantity=10000):
    required = {"Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
                "Customer ID", "Country", "source_sheet"}
    if not required <= set(raw.columns):
        raise ValueError(f"Missing raw columns: {sorted(required - set(raw.columns))}")
    missing = F.col("Customer ID").isNull() | (F.trim(F.col("Customer ID").cast("string")) == "")
    base = raw.select(
        F.trim(F.col("Invoice").cast("string")).alias("invoice_id"),
        F.upper(F.trim(F.col("StockCode").cast("string"))).alias("stock_code"),
        F.col("Description").cast("string").alias("description"),
        F.expr("try_cast(Quantity as bigint)").alias("quantity"),
        F.expr("try_cast(InvoiceDate as timestamp)").alias("invoice_date"),
        F.expr("try_cast(Price as double)").alias("unit_price"),
        F.expr("try_cast(`Customer ID` as bigint)").alias("customer_id"),
        F.trim(F.col("Country").cast("string")).alias("country"),
        F.col("source_sheet"), missing.alias("_missing"),
        F.expr("try_cast(Quantity as double)").alias("_quantity_numeric"),
        F.expr("try_cast(`Customer ID` as double)").alias("_customer_numeric"))
    invalid = (F.col("quantity").isNull() | F.col("invoice_date").isNull()
               | F.col("customer_id").isNull() | F.col("unit_price").isNull()
               | F.isnan("unit_price") | (F.abs(F.col("unit_price")) == float("inf"))
               | (F.col("_quantity_numeric") != F.col("quantity"))
               | (F.col("_customer_numeric") != F.col("customer_id"))
               | (F.col("customer_id") <= 0))
    for column in ("invoice_id", "stock_code", "country"):
        invalid = invalid | F.col(column).isNull() | (F.length(F.col(column)) == 0)
    cancellation = F.upper(F.col("invoice_id")).startswith("C")
    invalid_sign = ((cancellation & (F.col("quantity") >= 0))
                    | (~cancellation & (F.col("quantity") <= 0)))
    # Only merchandise codes: five digits, optionally followed by letters.
    reason = (F.when(F.col("_missing"), "missing_customer_id")
              .when(invalid, "invalid_types_or_required_fields")
              .when(F.col("unit_price") <= 0, "nonpositive_price")
              .when(~F.col("stock_code").rlike(r"^[0-9]{5}[A-Z]*$"), "non_product_stock_code")
              .when(invalid_sign, "invalid_quantity_sign"))
    base = base.withColumn("_reason", reason)
    window = Window.partitionBy(*BUSINESS_COLUMNS, "_reason").orderBy(F.col("source_sheet").asc_nulls_first())
    classified = (base.withColumn("_duplicate_number", F.row_number().over(window))
                  .withColumn("_reason", F.when(F.col("_reason").isNull() &
                                               (F.col("_duplicate_number") > 1), "exact_duplicates")
                              .when(F.col("_reason").isNull() & cancellation, "cancellations_to_returns")
                              .otherwise(F.col("_reason")))
                  .withColumn("is_quantity_outlier", F.abs(F.col("quantity")) > outlier_quantity))
    counts = {row._reason: row.n for row in classified.groupBy("_reason")
              .agg(F.count("*").alias("n")).collect()}
    remaining = sum(counts.values())
    rules = []
    for rule in RULES:
        removed = counts.get(rule, 0)
        rules.append({"rule": rule, "before": remaining, "removed": removed,
                      "after": remaining - removed})
        remaining -= removed
        log.log(logging.WARNING if removed else logging.INFO, "quality_rule",
                extra={"context": rules[-1]})
    columns = [*BUSINESS_COLUMNS, "source_sheet", "is_quantity_outlier"]
    purchases = classified.where(F.col("_reason").isNull()).select(*columns)
    returns = classified.where(F.col("_reason") == "cancellations_to_returns").select(*columns)
    outliers = classified.where(F.col("is_quantity_outlier")).groupBy("_reason").count().collect()
    flags = {r._reason: r["count"] for r in outliers}
    audit = {"input_rows": sum(counts.values()), "purchase_rows": counts.get(None, 0),
             "return_rows": counts.get("cancellations_to_returns", 0), "rules": rules,
             "outlier_threshold_units": outlier_quantity,
             "outlier_purchase_rows": flags.get(None, 0),
             "outlier_return_rows": flags.get("cancellations_to_returns", 0)}
    return purchases, returns, audit
