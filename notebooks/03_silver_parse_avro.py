# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## Parsing messages general processing

# COMMAND ----------

# MAGIC %run ../config/01_config

# COMMAND ----------

import requests
from pyspark.sql.avro.functions import from_avro
from pyspark.sql.functions import col, length

# COMMAND ----------

dbutils.widgets.dropdown("topic_key", "frame_baby", list(TOPICS.keys()), "Topic Key")
topic_key = dbutils.widgets.get("topic_key")
cfg = get_topic_config(topic_key)

# COMMAND ----------

from lib.crud_kafka import kafka_connection_test

# Ensure schema registry is loaded
kafka_connection_test(KAFKA_SERVERS, SCHEMA_REGISTRY_URL)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Serializing options

# COMMAND ----------

sr_options = {
    "mode": "PERMISSIVE",                  # invalid/non-Avro rows become NULL instead of crashing
    "avroSchemaEvolutionMode": "restart",  # stops cleanly if schema evolves; restart picks up new version
}

# COMMAND ----------

# read from the bronze table
bronze_stream = spark.readStream.table(cfg["bronze_table"])

# COMMAND ----------

silver_df = (
    bronze_stream.select(
        col("kafka_key"),

        # Serilaize using our registered schema
        from_avro(
            data=col("raw_value"),
            subject=cfg["subject"],
            schemaRegistryAddress=SCHEMA_REGISTRY_URL,
            options=sr_options,
        ).alias("data"),

        col("topic"),
        col("partition"),
        col("offset"),
        col("kafka_timestamp"),
        col("ingested_at"),
    )
    .select(
        "kafka_key",
        "data.*",   # columns in the messsage content
        "topic",
        "partition",
        "offset",
        "kafka_timestamp",
        "ingested_at",
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Store results in silver delta table

# COMMAND ----------


from lib.crud_delta_table import write_to_delta_table 

query = write_to_delta_table(silver_df, cfg["silver_table"], cfg["silver_checkpoint"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quick display to show what is loaded

# COMMAND ----------

display(
    spark.table(cfg["silver_table"])
    .select(
        "stream_id",
        "device_id",
        "frame_index",
        "timestamp_ms",
        "content_type",
        length("frame_data").alias("frame_size_bytes"),
        "offset",
        "kafka_timestamp",
    )
    .orderBy(col("offset").desc())
    .limit(10)
)
