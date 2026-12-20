# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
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

from lib.crud_kafka import kafka_connection_test, read_from_kafka

# Ensure schema registry is loaded
kafka_connection_test(KAFKA_SERVERS, SCHEMA_REGISTRY_URL)


# COMMAND ----------

raw_stream = read_from_kafka(spark, KAFKA_SERVERS, cfg["topic"])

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


from lib.crud_delta_table import write_to_delta_table 

query = write_to_delta_table(bronze_df, cfg["bronze_table"], cfg["bronze_checkpoint"])

# COMMAND ----------

display(spark.table(cfg["bronze_table"]).orderBy(col("offset").desc()).limit(10))
