# Kafka and ingestion configuration

Docker Compose runs the single Kafka node in KRaft combined broker/controller mode; ZooKeeper is not used. The cluster ID is fixed in Compose and Kafka metadata/logs persist in the `kafka_data` named volume. Local clients continue to connect to `localhost:9092`.

Kafka UI is available at `http://localhost:8080`. It connects to Kafka over the Compose-only `kafka:29092` internal listener; host tools and the ingestion service use `localhost:9092` through the external listener.

The ingestion service publishes UTF-8 JSON records to `raw_mentions` and malformed records to `dead_letter`. The Spark job also publishes crisis alert events (`create`, `escalate`, `resolve`) to `alerts`. In Docker Compose, `kafka-init` creates `raw_mentions`, `dead_letter`, and `alerts` before Spark starts. The documented retention defaults are 7 days for `raw_mentions`, 30 days for `alerts`, and 14 days for `dead_letter`; topic retention is configured on the Kafka broker, not by the Python producer.

Run the service from the repository root with `python -m src.ingestion.service`. It reads `.env` and publishes with `post_id` as the Kafka key. If Kafka is unavailable, messages are persisted to the SQLite file at `INGESTION_SPOOL_PATH` and sent in order when connectivity returns. To also archive crawled records locally as daily JSONL files (`<source>_YYYY-MM-DD.jsonl`), set `INGESTION_ARCHIVE_DIR` (or pass `--archive-dir <path> --archive-mode normalized|raw`, or set `"archive_dir"` per source in `configs/ingestion_sources.json`).

## Configure sources

Edit `configs/ingestion_sources.json` (or set `INGESTION_SOURCES_FILE` in `.env` / pass `--config <path>` to `python -m src.ingestion.service`). Set `"enabled": false` on any entry to temporarily disable a source without removing it. See `configs/ingestion_sources.example.json` for a multi-platform template. Example:

```json
[
  {
    "name": "google-news-apify",
    "type": "apify",
    "actor_id": "vendor/actor-name",
    "platform": "news",
    "interval_seconds": 900,
    "wait_for_finish_seconds": 300,
    "actor_input": { "searchQuery": "VinFast" }
  },
  {
    "name": "local-crawler-export",
    "type": "jsonl",
    "path": "data/raw/crawler-export.jsonl",
    "platform": "news",
    "interval_seconds": 300
  }
]
```

Apify sources support single `APIFY_API_TOKEN` or rotating pools via `APIFY_API_TOKENS`, and sources with `"use_brand_registry": true` dynamically build queries from active rows in PostgreSQL `brand_registry`. Public Reddit feeds can be polled without Apify via `"type": "reddit"` (using Reddit `.json` with automatic Arctic Shift fallback). The JSONL adapter is a simple bridge for crawler tools that export one JSON object per line. To integrate another tool directly, implement `SourceAdapter.fetch_records()` in `src/ingestion/adapters.py` and register it in `build_adapter`.

## Canonical message

The normalized record preserves the `raw_mentions` fields in `docs/data_architecture.md` and adds `source: {adapter, record_id}` provenance. Missing follower counts and verification status remain `null`; missing engagement counters become zero. Invalid records are sent to `dead_letter` with the source, error and original item. Repeated crawls are published so downstream consumers can retain engagement history.
