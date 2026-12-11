# Real-Time Reputation & Crisis Monitoring

This project contains a working ingestion prototype and entity-linking modules for a real-time reputation and crisis monitoring platform. Model training and automatic labeling notebooks are for preparing training data; they are not production streaming jobs.

## Objectives
- Collect public posts related to brands and entities
- Clean, normalize, and analyze Vietnamese text
- Detect brand mentions and extract sentiment, topic, emotion, and harmfulness signals
- Compute a Crisis Risk Score for each article and for the brand aggregate level
- Detect anomalies over time windows and trigger alerts

## Proposed architecture
Apify -> Kafka -> Spark Structured Streaming -> entity linking + Phase-B XLM-RoBERTa (ONNX) -> Postgres/TimescaleDB -> Grafana

## Project structure
- `docs/`: architecture, research notes, and operational guidance
- `src/`: source code for business modules
- `configs/`: configuration for Kafka, Spark, Postgres, and Grafana
- `data/`: raw data, processed data, and sample files
- `notebooks/`: exploratory analysis and model prototyping
- `scripts/`: bootstrap, deployment, and training scripts
- `tests/`: unit and integration tests

## Quick start
1. Set up a Python environment
2. Create `.env` from `.env.example`
3. Run `docker compose up --build -d` to start Kafka, Postgres, and the Spark analysis stream
4. Configure `INGESTION_SOURCES_JSON` and `APIFY_API_TOKEN` in `.env`
5. Run `python -m src.ingestion.service` to poll configured crawler adapters and publish to Kafka; follow Spark with `docker compose logs -f spark`
6. Open Grafana at http://localhost:3000 (default `admin` / `admin`) — the TimescaleDB datasource and the `Reputation & Crisis Monitoring` dashboard are provisioned automatically

To run the analysis pipeline without Kafka/Spark/Postgres (entity linking + ONNX classifier + CRS):

```powershell
python -m src.processing.post_analysis `
  --input data/samples/news_ingestion_test.jsonl `
  --output data/processed/analyzed.jsonl `
  --limit 20
```

Add `--no-linking --brand-id vinfast` to skip NER and score every article against a fixed brand. `--no-calibration` disables the Isotonic calibrators.

## Kafka consumer & first run

`docker compose up` starts a one-shot `kafka-init` service that creates
`raw_mentions` and `dead_letter` before Spark starts. Without it Spark crashes
with `UnknownTopicOrPartitionException` and restarts in a loop.

Kafka UI (http://localhost:8080) lists a consumer group only after the Spark
stream has finished its first micro-batch. On a cold start that batch waits for
the Tier-4 NER model (`Davlan/xlm-roberta-base-ner-hrl`, ~1.1 GB) to download, so
the **Consumers** tab stays empty for several minutes. The model is cached in the
`hf_cache` Docker volume, so the download happens only once.

```powershell
# consumer group, partitions and lag (name comes from KAFKA_CONSUMER_GROUP)
docker compose exec kafka kafka-consumer-groups --bootstrap-server localhost:29092 `
  --describe --group reputation-spark-consumer

# watch the first micro-batch
docker compose logs -f spark
```

Set `NER_ENABLED=false` to skip the download and use the regex NER fallback for
a fast smoke test:

```powershell
$env:NER_ENABLED="false"; docker compose up -d spark
```

`SPARK_KAFKA_STARTING_OFFSETS` defaults to `latest`, so messages produced before
Spark starts are not processed. Use `earliest` (and clear the `spark_checkpoints`
volume once) to replay older test data.

Environment variables and `.env` loading are centralized in `src/config/settings.py`; application modules should consume the shared `settings` object instead of reading process environment directly.

Key analysis settings: `TEXT_ANALYSIS_ENABLED`, `PHASE_B_MODEL_DIR`, `CRISIS_THRESHOLD_DEFAULT`, `CRISIS_THRESHOLD_SENSITIVE`.

## Grafana dashboard

Grafana has no Python runtime, so the dashboard is generated from Python and
loaded through file provisioning. The source of truth is
`scripts/build_grafana_dashboard.py`; edit it, then regenerate the JSON:

```powershell
python scripts/build_grafana_dashboard.py            # writes configs/grafana/dashboards/reputation-overview.json
python scripts/build_grafana_dashboard.py --check    # CI guard for stale JSON
```

See `configs/grafana/README.md` for the panel list, datasource wiring and
troubleshooting.

## Notes
The ingestion service supports scheduled Apify Actor runs and JSONL crawler exports, normalizes records, routes invalid items to Kafka dead-letter topic, and persists pending Kafka messages in a local SQLite spool during broker outages.

The Spark MVP consumes `raw_mentions`, writes raw posts to `raw_posts`, entity links to `post_entities`, and Phase-B classifications plus CRS to `posts_scored`. The classifier comes from `models/phase_b_domain/crisis_model_int8.onnx` (sentiment, emotion, 12-label crisis taxonomy, spam). BCI window aggregation, duplicate detection and alert dispatch are not implemented yet; see `configs/spark/README.md`.
