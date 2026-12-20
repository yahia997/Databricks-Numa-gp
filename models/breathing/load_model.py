# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "huggingface_hub",
# ]
# ///
# MAGIC %md
# MAGIC ## Loads models from hugging face to models volume in numa project

# COMMAND ----------

# MAGIC %pip install huggingface_hub

# COMMAND ----------

# MAGIC %md
# MAGIC Ensure you gave reqired permissions to the token, read on the repositories

# COMMAND ----------

from huggingface_hub import hf_hub_download

hf_token = dbutils.secrets.get(scope="numa-secrets", key="hf-token")

local_path = hf_hub_download(
    repo_id="numa-models/breathing",
    filename="breath_unified.onnx",   # exact path inside the HF repo
    local_dir="/Volumes/workspace/numa/models",
    token=hf_token,
)
print("Saved to:", local_path)
