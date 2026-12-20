# Databricks notebook source
# MAGIC %pip install onnxruntime opencv-python-headless

# COMMAND ----------

import sys
import numpy as np

# Absolute path to your Numa/models folder so imports work from any subfolder
sys.path.append("/Workspace/Users/yahiamahmoood333@gmail.com/Numa/models")

# COMMAND ----------

from pose.estimator import JOINT_NAMES, PoseEstimator
from pose.preprocessing import decode_image_bytes

MODEL_PATH = "/Volumes/workspace/numa/models/vitpose_base_int8_merged.onnx"

# COMMAND ----------

estimator = PoseEstimator(model_path=MODEL_PATH, intra_threads=2, inter_threads=1)

print("Loaded PoseEstimator from:", MODEL_PATH)