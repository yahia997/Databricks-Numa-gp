# Databricks notebook source
# MAGIC %pip install onnxruntime opencv-python-headless

# COMMAND ----------

from typing import Iterator
import pandas as pd
from pyspark.sql.functions import col
from pyspark.sql.types import (
    ArrayType,
    FloatType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# COMMAND ----------

SOURCE_TABLE = "workspace.numa.silver_frame_baby"
TARGET_TABLE = "workspace.numa.silver_frame_poses"
CHECKPOINT = "/Volumes/workspace/numa/checkpoints/silver_frame_poses"
MODEL_PATH = "/Volumes/workspace/numa/models/vitpose_base_int8_merged.onnx"
MODEL_VERSION = "vitpose_base_int8_merged"
MODELS_DIR = "/Workspace/Users/yahiamahmoood333@gmail.com/Numa/models"

# COMMAND ----------

KEYPOINT_STRUCT = StructType([
    StructField("name", StringType(), False),
    StructField("x", FloatType(), False),
    StructField("y", FloatType(), False),
    StructField("confidence", FloatType(), False),
])

# COMMAND ----------

OUTPUT_SCHEMA = StructType([
    StructField("stream_id", StringType(), True),
    StructField("device_id", StringType(), True),
    StructField("frame_index", LongType(), True),
    StructField("timestamp_ms", TimestampType(), True),
    StructField("model_version", StringType(), False),
    StructField("status", StringType(), False),  # "ok" or "decode_error"
    StructField("keypoints", ArrayType(KEYPOINT_STRUCT), True),
    StructField("offset", LongType(), True),
    StructField("kafka_timestamp", TimestampType(), True),
])

# COMMAND ----------

def run_pose_inference(iterator: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    import sys

    # Runs on the WORKER process, so add MODELS_DIR here (not just in the notebook!)
    if MODELS_DIR not in sys.path:
        sys.path.append(MODELS_DIR)

    from pose.estimator import JOINT_NAMES, PoseEstimator
    from pose.preprocessing import decode_image_bytes

    # Loaded ONCE per partition/worker, then reused for every batch below
    estimator = PoseEstimator(model_path=MODEL_PATH, intra_threads=2, inter_threads=1)

    for pdf in iterator:
        out_rows = []
        for row in pdf.itertuples(index=False):
            raw_bytes = row.frame_data
            status = "ok"
            keypoints_list = None

            try:
                if raw_bytes is None or len(raw_bytes) == 0:
                    raise ValueError("Empty frame_data")

                bgr_frame = decode_image_bytes(bytes(raw_bytes), as_rgb=False)
                kp = estimator.predict(bgr_frame)  # shape: (17, 3)

                keypoints_list = [
                    {
                        "name": JOINT_NAMES[i],
                        "x": float(kp[i, 0]),
                        "y": float(kp[i, 1]),
                        "confidence": float(kp[i, 2]),
                    }
                    for i in range(len(JOINT_NAMES))
                ]
            except Exception as exc:
                # One corrupt/dummy frame won't crash the whole streaming job
                status = f"error: {type(exc).__name__}: {str(exc)[:200]}"

            out_rows.append({
                "stream_id": row.stream_id,
                "device_id": row.device_id,
                "frame_index": row.frame_index,
                "timestamp_ms": row.timestamp_ms,
                "model_version": MODEL_VERSION,
                "status": status,
                "keypoints": keypoints_list,
                "offset": row.offset,
                "kafka_timestamp": row.kafka_timestamp,
            })

        yield pd.DataFrame(out_rows)


# COMMAND ----------

silver_stream = (
    spark.readStream.table(SOURCE_TABLE)
    .filter(col("stream_id").isNotNull())  # skip invalid non-Avro rows
    .select(
        "stream_id",
        "device_id",
        "frame_index",
        "timestamp_ms",
        "frame_data",
        "offset",
        "kafka_timestamp",
    )
)

poses_df = silver_stream.mapInPandas(run_pose_inference, schema=OUTPUT_SCHEMA)

query = (
    poses_df.writeStream.format("delta")
    .outputMode("append")
    .option("checkpointLocation", CHECKPOINT)
    .trigger(availableNow=True)  # processes all waiting frames and stops cleanly
    .toTable(TARGET_TABLE)
)
query.awaitTermination()

print("Pose inference complete!")


# COMMAND ----------

display(
    spark.table(TARGET_TABLE)
    .orderBy(col("offset").desc())
    .limit(10)
)
