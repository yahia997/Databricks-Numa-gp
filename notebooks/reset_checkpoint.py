# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC ## To reset checkpoints for testing and development
# MAGIC Also can be used at some cases in production if needed

# COMMAND ----------

TARGET_TABLE = "workspace.numa.silver_frame_poses"
CHECKPOINT = "/Volumes/workspace/numa/checkpoints/silver_frame_poses"

# COMMAND ----------

spark.sql(f"DROP TABLE IF EXISTS {TARGET_TABLE}")
dbutils.fs.rm(CHECKPOINT, recurse=True)
print("Reset complete!")
