# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS workspace.default.checkpoints;

# COMMAND ----------

# DBTITLE 1,Test Connecting with Local Running Kafka Brocker
import requests
from pyspark.sql.avro.functions import from_avro
from pyspark.sql.functions import col

KAFKA_SERVERS = "wxaip-197-135-1-193.run.pinggy-free.link:44987"
SCHEMA_REGISTRY_URL = "https://xjwkc-197-135-1-193.run.pinggy-free.link"
TOPIC_NAME = "frame-baby"
CHECKPOINT = "/Volumes/workspace/default/checkpoints/frame_baby_avro_v1"
TABLE_NAME = "workspace.default.frame_baby_silver"

# 1. Quick sanity check: verify Databricks can reach your local Schema Registry
print("Subjects:", requests.get(f"{SCHEMA_REGISTRY_URL}/subjects", timeout=15).json())

# 2. Stream Kafka topic & decode Avro via Schema Registry
raw_df = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", KAFKA_SERVERS)
    .option("subscribe", TOPIC_NAME)
    .option("startingOffsets", "earliest")
    .load()
)

parsed_df = (
    raw_df.select(
        col("key").cast("string").alias("kafka_key"),
        from_avro(
            data=col("value"),
            subject=f"{TOPIC_NAME}-value",
            schemaRegistryAddress=SCHEMA_REGISTRY_URL,
            options={
                "mode": "PERMISSIVE",
                "avroSchemaEvolutionMode": "restart",
            },
        ).alias("data"),
        col("topic"),
        col("partition"),
        col("offset"),
        col("timestamp").alias("kafka_timestamp"),
    )
    .select("kafka_key", "data.*", "topic", "partition", "offset", "kafka_timestamp")
)

query = (
    parsed_df.writeStream.format("delta")
    .outputMode("append")
    .option("checkpointLocation", CHECKPOINT)
    .option("mergeSchema", "true")
    .trigger(availableNow=True)
    .toTable(TABLE_NAME)
)
query.awaitTermination()

display(spark.table(TABLE_NAME))
