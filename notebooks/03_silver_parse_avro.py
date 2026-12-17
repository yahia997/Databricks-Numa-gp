# Databricks notebook source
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

if not SCHEMA_REGISTRY_URL:
    raise ValueError("Paste your active Schema Registry HTTPS URL into the 'schema_registry_url' widget.")

# COMMAND ----------

# quick check every thing is working
subjects = requests.get(f"{SCHEMA_REGISTRY_URL}/subjects", timeout=15).json()
print("Schema Registry subjects:", subjects)
print(f"Decoding '{cfg['bronze_table']}' -> '{cfg['silver_table']}' using subject '{cfg['subject']}'")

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

query = (
    silver_df.writeStream.format("delta")
    .outputMode("append")
    .option("checkpointLocation", cfg["silver_checkpoint"])
    .option("mergeSchema", "true")
    .trigger(availableNow=True)
    .toTable(cfg["silver_table"])
)
query.awaitTermination()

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