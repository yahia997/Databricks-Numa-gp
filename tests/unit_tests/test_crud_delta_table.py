from unittest.mock import MagicMock
from lib.crud_delta_table import write_to_delta_table


def _mock_stream():
    df = MagicMock()
    writer = df.writeStream.format.return_value
    writer.outputMode.return_value = writer
    writer.option.return_value = writer
    writer.trigger.return_value = writer
    query = MagicMock()
    writer.toTable.return_value = query
    return df, writer, query


def test_write_to_delta_table_defaults():
    df, writer, expected_query = _mock_stream()

    result = write_to_delta_table(df, "bronze.sensor_readings", "/checkpoints/bronze")

    df.writeStream.format.assert_called_once_with("delta")
    writer.outputMode.assert_called_once_with("append")
    writer.option.assert_called_once_with("checkpointLocation", "/checkpoints/bronze")
    writer.trigger.assert_called_once_with(availableNow=True)
    writer.toTable.assert_called_once_with("bronze.sensor_readings")
    expected_query.awaitTermination.assert_called_once_with()
    assert result is expected_query


def test_write_to_delta_table_custom_mode():
    df, writer, expected_query = _mock_stream()

    write_to_delta_table(df, "silver.aggregates", "/checkpoints/silver", mode="complete")

    writer.outputMode.assert_called_once_with("complete")
    writer.toTable.assert_called_once_with("silver.aggregates")
    expected_query.awaitTermination.assert_called_once_with()
