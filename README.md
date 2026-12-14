# Real-Time Reputation & Crisis Monitoring

This project contains a working ingestion prototype and entity-linking modules for a real-time reputation and crisis monitoring platform. Model training and automatic labeling notebooks are for preparing training data; they are not production streaming jobs.

## Objectives
- Collect public posts related to brands and entities
- Clean, normalize, and analyze Vietnamese text
- Detect brand mentions and extract sentiment, topic, emotion, and harmfulness signals
- Compute a Crisis Risk Score for each article and for the brand aggregate level
- Detect anomalies over time windows and trigger alerts

## Proposed architecture
Apify / Reddit / JSONL -> Kafka (`raw_mentions` / `dead_letter`) -> Spark Structured Streaming (Entity Linking + MinHash/LSH Dedup + Phase-B XLM-RoBERTa ONNX + Snapshot Propagation/CRS + BCI Windows + Alerts) -> Postgres/TimescaleDB & Kafka (`alerts`) / Webhook -> Grafana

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
4. Configure crawl sources in `configs/ingestion_sources.json` (or point `INGESTION_SOURCES_FILE` to a custom JSON file; see `configs/ingestion_sources.example.json`) and set `APIFY_API_TOKEN` / `APIFY_API_TOKENS` in `.env` if using Apify sources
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
`raw_mentions`, `dead_letter`, and `alerts` before Spark starts. Without it Spark
crashes with `UnknownTopicOrPartitionException` and restarts in a loop.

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

Key analysis and alerting settings: `TEXT_ANALYSIS_ENABLED`, `PHASE_B_MODEL_DIR`, `CRISIS_THRESHOLD_DEFAULT`, `CRISIS_THRESHOLD_SENSITIVE`, `DUPLICATE_DETECTION_ENABLED`, `DUPLICATE_SIMILARITY_THRESHOLD`, `DUPLICATE_LOOKBACK_HOURS`, `SCORING_OVERRIDES_PATH`, `ALERT_MIN_LEVEL`, `ALERT_COOLDOWN_MINUTES`, `ALERT_WEBHOOK_URL`, `APIFY_API_TOKENS`.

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
The ingestion service supports scheduled Apify Actor runs (with multi-token rotation via `APIFY_API_TOKENS`), public Reddit JSON + Arctic Shift fallback (`type: "reddit"`), dynamic query generation from PostgreSQL `brand_registry` (`use_brand_registry: true`), and JSONL crawler exports. It normalizes records, routes invalid items to Kafka `dead_letter`, and persists pending Kafka messages in a local SQLite spool during broker outages.

The Spark streaming job consumes `raw_mentions`, deduplicates by `post_id` within each micro-batch, runs 4-tier entity linking, MinHash/LSH near-duplicate detection (`is_duplicate`, `cluster_id`), engagement snapshot propagation (`velocity`, `acceleration` against `engagement_snapshots`), and Phase-B ONNX classification (`models/phase_b_domain/crisis_model_int8.onnx` for sentiment, emotion, 12-label crisis taxonomy, and spam). It computes per-post CRS (including `configs/scoring_overrides.json` industry multipliers and spam/duplicate discounting), upserts into `raw_posts`, `post_entities`, `engagement_snapshots`, and `posts_scored`, aggregates sliding-window BCI (`5m`, `15m`, `60m`, `24h`) into `brand_metrics`, and evaluates anti-flapping alerts into `alerts`, optional `ALERT_WEBHOOK_URL`, and the Kafka `alerts` topic.
