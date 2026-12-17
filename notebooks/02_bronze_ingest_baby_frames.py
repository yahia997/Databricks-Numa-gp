# Databricks notebook source
# MAGIC %md
# MAGIC ## Ingesting Baby frames from Kafka Topic

# COMMAND ----------

# MAGIC %run ../config/01_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## Connecting with The kafka topic

# COMMAND ----------

from pyspark.sql.functions import col, current_timestamp

# choosing one topic
dbutils.widgets.dropdown("topic_key", "frame_baby", list(TOPICS.keys()), "Topic Key")
topic_key = dbutils.widgets.get("topic_key")

# COMMAND ----------

cfg = get_topic_config(topic_key)

# COMMAND ----------

if not KAFKA_SERVERS:
    raise ValueError("Paste your active Pinggy TCP host:port into the 'kafka_servers' widget at the top.")

if not SCHEMA_REGISTRY_URL:
    raise ValueError("Paste your active Pinggy HTTPS URL into the 'schema_registry_url' widget.")

# COMMAND ----------

import requests

# Ensure schema registry is loaded
subjects = requests.get(f"{SCHEMA_REGISTRY_URL}/subjects", timeout=15).json()
print("Schema Registry subjects:", subjects)
print(f"Reading '{cfg['topic']}' from {KAFKA_SERVERS} -> {cfg['bronze_table']}")

# COMMAND ----------

raw_stream = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", KAFKA_SERVERS)
    .option("subscribe", cfg["topic"])
    .option("startingOffsets", "earliest") # read from the ealiest messages
    .load()
)

# COMMAND ----------

# MAGIC %md
# MAGIC Note: raw_value will show binary bytes—that's expected because Kafka messages are stored as raw Avro bytes until you decode them.

# COMMAND ----------

bronze_df = raw_stream.select(
    col("key").cast("string").alias("kafka_key"),
    col("value").alias("raw_value"), # here the raw value resides
    col("topic"),
    col("partition"),
    col("offset"),
    col("timestamp").alias("kafka_timestamp"),
    current_timestamp().alias("ingested_at"),
)

# COMMAND ----------

query = (
    bronze_df.writeStream.format("delta")
    .outputMode("append")
    .option("checkpointLocation", cfg["bronze_checkpoint"])
    .trigger(availableNow=True)
    .toTable(cfg["bronze_table"])
)
query.awaitTermination()

# COMMAND ----------

display(spark.table(cfg["bronze_table"]).orderBy(col("offset").desc()).limit(10))