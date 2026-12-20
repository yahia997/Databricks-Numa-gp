
def write_to_delta_table(df, table, checkpoint_location, mode="append"):
    query = (
        df.writeStream.format("delta")
        .outputMode(mode)
        .option("checkpointLocation", checkpoint_location)
        .trigger(availableNow=True)
        .toTable(table)
    )
    query.awaitTermination()
    return query
