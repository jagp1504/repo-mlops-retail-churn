"""Customer-level features from transactions strictly before one cutoff."""
from pyspark.sql import Window
from pyspark.sql import functions as F


def build_features(purchases, returns, cutoff, active_window_days=365):
    if active_window_days <= 0:
        raise ValueError("active_window_days must be positive")
    cutoff_ts = F.to_timestamp(F.lit(cutoff))
    history = purchases.where(F.col("invoice_date") < cutoff_ts)
    amount = F.col("quantity") * F.col("unit_price")
    aggregations = [
        F.min("invoice_date").alias("_first"), F.max("invoice_date").alias("_last"),
        F.countDistinct("invoice_id").alias("frequency_lifetime"),
        F.sum(amount).alias("_monetary_lifetime"), F.sum("quantity").alias("_units"),
        F.countDistinct("stock_code").alias("distinct_products"),
        F.max(F.struct("invoice_date", "invoice_id", "stock_code", "country")).alias("_latest"),
    ]
    for days in (30, 90, 180, 365):
        inside = F.col("invoice_date") >= cutoff_ts - F.expr(f"INTERVAL {days} DAYS")
        aggregations.extend([
            F.countDistinct(F.when(inside, F.col("invoice_id"))).alias(f"frequency_{days}d"),
            F.sum(F.when(inside, amount).otherwise(0.0)).alias(f"monetary_{days}d"),
        ])
    previous = ((F.col("invoice_date") >= cutoff_ts - F.expr("INTERVAL 180 DAYS")) &
                (F.col("invoice_date") < cutoff_ts - F.expr("INTERVAL 90 DAYS")))
    aggregations.append(F.sum(F.when(previous, amount).otherwise(0.0)).alias("monetary_previous_90d"))
    result = history.groupBy("customer_id").agg(*aggregations)
    result = result.where(F.col("_last") >= cutoff_ts - F.expr(f"INTERVAL {int(active_window_days)} DAYS"))
    invoices = history.groupBy("customer_id", "invoice_id").agg(F.min("invoice_date").alias("_date"))
    sequence = Window.partitionBy("customer_id").orderBy("_date", "invoice_id")
    gaps = (invoices.withColumn("_previous", F.lag("_date").over(sequence))
            .withColumn("_gap", (F.col("_date").cast("long") - F.col("_previous").cast("long")) / 86400)
            .groupBy("customer_id").agg(F.avg("_gap").alias("mean_days_between_purchases"),
                                         F.stddev_samp("_gap").alias("std_days_between_purchases")))
    returned = (returns.where(F.col("invoice_date") < cutoff_ts).groupBy("customer_id")
                .agg(F.sum(F.abs(F.col("quantity"))).alias("_returned_units")))
    result = result.join(gaps, "customer_id", "left").join(returned, "customer_id", "left")
    result = (result.fillna({"mean_days_between_purchases": 0.0,
                             "std_days_between_purchases": 0.0, "_returned_units": 0})
              .withColumn("cutoff", F.to_date(F.lit(cutoff)))
              .withColumn("recency_days", F.datediff(cutoff_ts, F.col("_last")))
              .withColumn("tenure_days", F.datediff(cutoff_ts, F.col("_first")))
              .withColumn("avg_basket_value", F.col("_monetary_lifetime") / F.col("frequency_lifetime"))
              .withColumn("return_ratio", F.col("_returned_units") / (F.col("_units") + F.col("_returned_units")))
              .withColumn("is_uk", (F.col("_latest.country") == "United Kingdom").cast("int"))
              .withColumn("monetary_trend_90d", (F.col("monetary_90d") - F.col("monetary_previous_90d")) /
                          (F.col("monetary_previous_90d") + F.lit(1.0))))
    return result.drop("_first", "_last", "_monetary_lifetime", "_units", "_latest", "_returned_units")
