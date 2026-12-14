# Spark Streaming & Analysis Pipeline

The Compose `spark` service runs `src.streaming.spark_job` in local Spark mode:

1. Consume canonical JSON messages from Kafka topic `raw_mentions`.
2. Validate each message, route malformed values to `dead_letter`, and deduplicate by `post_id` within each micro-batch.
3. Load partition context from PostgreSQL (`engagement_snapshots` history + 14-day baseline, and recent `raw_posts` for cross-batch MinHash/LSH lookback), then run 4-tier entity linking, MinHash/LSH near-duplicate clustering, Phase-B ONNX classification, and per-post CRS scoring (with `configs/scoring_overrides.json` industry multipliers and spam/duplicate discounting).
4. Batch-upsert into `raw_posts`, `post_entities`, `engagement_snapshots`, and `posts_scored`.
5. Aggregate sliding-window BCI metrics (`5m`, `15m`, `60m`, `24h`) into `brand_metrics` and evaluate anti-flapping alerts into `alerts`, `ALERT_WEBHOOK_URL` (if set), and the Kafka `alerts` topic.

The Phase-B artifacts are mounted read-only from `./models` at `/app/models`. `TEXT_ANALYSIS_ENABLED=true` (the default) makes Spark fail fast at startup when the ONNX file, config, or tokenizer is missing.

The Spark service is included in `docker compose up --build -d`. View its output with:

```powershell
docker compose logs -f spark
```

Ingestion can run from the host with `python -m src.ingestion.service`; its default Kafka endpoint is `localhost:9092`. In Compose, Spark connects to `kafka:29092`.

`post_entities` is created from `configs/postgres/03_post_entities.sql` when Postgres initializes a new data volume. The Phase-B probability columns come from `configs/postgres/04_text_analysis.sql`. For an existing volume, apply both migrations once:

```powershell
Get-Content configs\postgres\03_post_entities.sql | docker compose exec -T postgres psql -U postgres -d brand_monitor
Get-Content configs\postgres\04_text_analysis.sql | docker compose exec -T postgres psql -U postgres -d brand_monitor
```

The stream uses a persistent Docker volume at `/checkpoints/entity-linking`. `SPARK_KAFKA_STARTING_OFFSETS` applies only when Spark has no checkpoint; use `earliest` to read retained messages on first start, or `latest` (the default) to process new messages. Use a new checkpoint path to intentionally initialize a separate stream.

On its first run, Spark resolves the Kafka connector from Maven Central, so the Spark container needs outbound network access until the dependency is cached.

The job runs the full streaming pipeline end-to-end: entity linking, MinHash/LSH duplicate detection (`DUPLICATE_DETECTION_ENABLED`), engagement snapshot velocity/acceleration tracking, Phase-B text classification, per-post CRS scoring, BCI sliding-window aggregation (`brand_metrics`), and alert state-machine dispatch (`alerts` table + Kafka `alerts` topic + webhook).
