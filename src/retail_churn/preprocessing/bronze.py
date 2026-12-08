"""Preserve source column names and rows in a provenance-enriched Delta table."""
from pyspark.sql import functions as F


def write_bronze(raw, path, source_sha256):
    enriched = (raw.withColumn("ingested_at", F.current_timestamp())
                .withColumn("source_sha256", F.lit(source_sha256)))
    (enriched.write.format("delta").mode("overwrite")
     .option("overwriteSchema", "true")
     .option("delta.columnMapping.mode", "name")
     .save(path))
