# Databricks notebook source
# MAGIC %md
# MAGIC ### Creating schema for our project
# MAGIC - Catalog (workspace) → like a top-level workspace or database server container (often split by environment, e.g., dev, prod, or the default workspace in Free Edition).
# MAGIC
# MAGIC - Schema (numa) → like a database/namespace that groups your project's tables and files together.
# MAGIC
# MAGIC - Object (bronze_frame_baby, checkpoints) → either a Table (rows and columns) or a Volume (raw files like streaming checkpoints, JSON, or certificates).
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- select the catalog you are working on
# MAGIC USE CATALOG workspace

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS numa
# MAGIC COMMENT 'Numa graduation project - Kafka streaming pipelines (Bronze, Silver, Gold)';

# COMMAND ----------

# MAGIC %sql
# MAGIC -- create volume to store streaming checkpoints
# MAGIC CREATE VOLUME IF NOT EXISTS numa.checkpoints
# MAGIC COMMENT 'Offset tracking and state checkpoints for Kafka Structured Streaming jobs';

# COMMAND ----------

# MAGIC %sql
# MAGIC -- verify every thing is working
# MAGIC SHOW SCHEMAS IN workspace;
# MAGIC SHOW VOLUMES IN workspace.numa;