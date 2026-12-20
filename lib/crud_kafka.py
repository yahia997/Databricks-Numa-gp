
import requests

def schema_registry_connection_test(SCHEMA_REGISTRY_URL):
    if not SCHEMA_REGISTRY_URL:
        raise ValueError("Paste your active Pinggy HTTPS URL into the 'schema_registry_url' widget.")

    subjects = requests.get(f"{SCHEMA_REGISTRY_URL}/subjects", timeout=15).json()
    print("Schema Registry subjects:", subjects)

def kafka_connection_test(KAFKA_SERVERS, SCHEMA_REGISTRY_URL):
    if not KAFKA_SERVERS:
        raise ValueError("Paste your active Pinggy TCP host:port into the 'kafka_servers' widget at the top.")

    schema_registry_connection_test(SCHEMA_REGISTRY_URL)


def read_from_kafka(spark, bootstrap_servers, topic, starting_offset="earliest"):
    return (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", topic)
        .option("startingOffsets", starting_offset)
        .option("maxOffsetsPerTrigger", 50)
        .option("kafka.request.timeout.ms", "30000")
        .load()
    )