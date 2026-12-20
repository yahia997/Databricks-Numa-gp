# Databricks notebook source
# MAGIC %md
# MAGIC ## Seting up required Variables
# MAGIC - URLS: schema registry, kafka local running brocker.
# MAGIC - Kafka topic names
# MAGIC - Backend endpoints
# MAGIC - Any up comming constants

# COMMAND ----------

# MAGIC %md
# MAGIC ### Input widgets
# MAGIC Appear at the top of every notebook

# COMMAND ----------

# All those are parameter (variables) shared across the project
dbutils.widgets.text("catalog", "workspace", "1. Unity Catalog")
dbutils.widgets.text("schema", "numa", "2. Schema Name")
dbutils.widgets.text("kafka_servers", "hfbht-197-135-1-193.run.pinggy-free.link:38991", "3. Kafka Bootstrap Servers")
dbutils.widgets.text("schema_registry_url", "https://azwsf-197-135-1-193.run.pinggy-free.link", "4. Schema Registry URL")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Python variables

# COMMAND ----------

# how to use those variables in your python code, use the following syntax:
CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
KAFKA_SERVERS = dbutils.widgets.get("kafka_servers").strip()
SCHEMA_REGISTRY_URL = dbutils.widgets.get("schema_registry_url").strip().rstrip("/")

# COMMAND ----------

# shared checkpoint
CHECKPOINT_BASE = f"/Volumes/{CATALOG}/{SCHEMA}/checkpoints"

# COMMAND ----------

# MAGIC %md
# MAGIC ### Kafka Topics
# MAGIC You can add your configurations here in one place as a single source of truth

# COMMAND ----------

TOPICS = {
    "frame_baby": {
        "topic": "frame-baby", # The exact topics name (must match your topic name)
        "subject": "frame-baby-value", # Must match the schema registry name
        "bronze_table": f"{CATALOG}.{SCHEMA}.bronze_frame_baby",
        "bronze_checkpoint": f"{CHECKPOINT_BASE}/bronze_frame_baby",
        "silver_table": f"{CATALOG}.{SCHEMA}.silver_frame_baby",
        "silver_checkpoint": f"{CHECKPOINT_BASE}/silver_frame_baby",
    }
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Helper functions

# COMMAND ----------

# access existing kafka topics
def get_topic_config(key: str) -> dict:
    if key not in TOPICS:
        raise ValueError(f"Unknown topic key '{key}'. Valid keys: {list(TOPICS.keys())}")
    return TOPICS[key]

# COMMAND ----------

# To check kafka congiurations existing
def require_streaming_endpoints() -> None:
    if not KAFKA_SERVERS:
        raise ValueError("Missing 'kafka_servers' widget value. Paste your active Pinggy TCP host:port.")
    if not SCHEMA_REGISTRY_URL:
        raise ValueError("Missing 'schema_registry_url' widget value. Paste your active Pinggy HTTPS URL.")

# COMMAND ----------

print(f"Loaded config for {CATALOG}.{SCHEMA}")
print(f"Configured topics: {list(TOPICS.keys())}")
print(f"Checkpoints base: {CHECKPOINT_BASE}")
