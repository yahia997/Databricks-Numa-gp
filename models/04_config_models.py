# Databricks notebook source
# MAGIC %md
# MAGIC ### Configure catalogs for models
# MAGIC we models will be stored in databricks

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG workspace;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS numa.models
# MAGIC COMMENT 'ONNX model weights for Numa inference pipelines';

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW VOLUMES IN workspace.numa;

# COMMAND ----------

# MAGIC %md
# MAGIC Then upload your .onnx file via the Databricks UI:
# MAGIC
# MAGIC 1. Open Catalog (left sidebar) → workspace → numa → models.
# MAGIC 2. Click Upload to this volume and upload your model (e.g., vitpose.onnx).
# MAGIC 3. Its path in Databricks is now:

# COMMAND ----------

