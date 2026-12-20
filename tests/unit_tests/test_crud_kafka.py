from unittest.mock import MagicMock, call
import pytest
from lib.crud_kafka import read_from_kafka

def test_read_from_kafka_uses_default_offset():
    spark = MagicMock()
    reader = spark.readStream.format.return_value
    # Each .option(...) returns the same reader mock so chaining works
    reader.option.return_value = reader
    expected_df = MagicMock()
    reader.load.return_value = expected_df

    result = read_from_kafka(spark, "localhost:29092", "sensor-readings")

    spark.readStream.format.assert_called_once_with("kafka")
    assert reader.option.call_args_list == [
        call("kafka.bootstrap.servers", "localhost:29092"),
        call("subscribe", "sensor-readings"),
        call("startingOffsets", "earliest"),
    ]
    reader.load.assert_called_once_with()
    assert result is expected_df


def test_read_from_kafka_custom_offset():
    spark = MagicMock()
    reader = spark.readStream.format.return_value
    reader.option.return_value = reader

    read_from_kafka(spark, "broker:9092", "events", starting_offset="latest")

    assert call("startingOffsets", "latest") in reader.option.call_args_list
