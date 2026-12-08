"""Spark 4 / Delta 4 session factory. Requires Java 17+."""
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def create_spark(config):
    conf = config["spark"]
    builder = (SparkSession.builder.appName(conf["app_name"])
               .master(conf["master"])
               .config("spark.driver.memory", conf["driver_memory"])
               .config("spark.sql.shuffle.partitions", str(conf["shuffle_partitions"]))
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog",
                       "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
    return configure_spark_with_delta_pip(builder).getOrCreate()
