# Spark Entity-Linking Stream

The Compose `spark` service runs `src.streaming.spark_job` in local Spark mode:

1. Consume canonical JSON messages from Kafka topic `raw_mentions`.
2. Validate each message and send malformed values to `dead_letter`.
3. Run the multilingual entity linker and the Phase-B ONNX classifier once per Python worker partition.
4. Upsert each post into `raw_posts`, target-specific links into `post_entities`, and CRS scores into `posts_scored`.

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

The current job performs entity linking, text classification and per-post CRS scoring. BCI window aggregation, duplicate detection (MinHash/LSH), and alert generation are not part of this MVP.
