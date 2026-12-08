"""Attach inactivity over [cutoff, cutoff+90 days); reject censored snapshots."""
from datetime import date, timedelta

from pyspark.sql import functions as F


def attach_labels(features, purchases, cutoff, data_end, horizon_days=90):
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")
    end = date.fromisoformat(cutoff) + timedelta(days=horizon_days)
    if end > date.fromisoformat(data_end):
        return features.limit(0).withColumn("churn", F.lit(None).cast("int"))
    active = (purchases.where((F.col("invoice_date") >= F.to_timestamp(F.lit(cutoff))) &
                             (F.col("invoice_date") < F.to_timestamp(F.lit(end.isoformat()))))
              .select("customer_id").distinct().withColumn("_active", F.lit(1)))
    return (features.join(active, "customer_id", "left")
            .withColumn("churn", F.when(F.col("_active").isNull(), 1).otherwise(0)).drop("_active"))
