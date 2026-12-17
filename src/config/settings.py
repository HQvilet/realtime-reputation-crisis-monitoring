"""Load and convert environment variables in one place."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load a repository .env once; values already present in the process take precedence.
load_dotenv()


def _parse_token_list(single_token: str | None, raw_tokens: str | None) -> tuple[str, ...]:
    """Parse APIFY_API_TOKENS (comma-separated or JSON array) + APIFY_API_TOKEN."""
    tokens: list[str] = []
    if raw_tokens:
        stripped = raw_tokens.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    tokens.extend(str(item).strip() for item in parsed if str(item).strip())
            except json.JSONDecodeError:
                pass
        else:
            tokens.extend(part.strip() for part in stripped.split(",") if part.strip())
    if single_token and single_token.strip():
        tokens.append(single_token.strip())
    # Deduplicate while preserving order.
    return tuple(dict.fromkeys(tokens))


@dataclass(frozen=True)
class Settings:
    app_name: str
    log_level: str
    kafka_bootstrap_servers: str
    kafka_raw_topic: str
    kafka_dead_letter_topic: str
    kafka_alerts_topic: str
    kafka_consumer_group: str
    spark_master: str
    spark_checkpoint_location: str
    spark_kafka_starting_offsets: str
    spark_trigger_interval_seconds: int
    spark_max_offsets_per_trigger: int
    postgres_host: str
    postgres_port: int
    postgres_db: str
    postgres_user: str
    postgres_password: str
    database_url: str | None
    dashboard_url: str
    streamlit_port: int
    apify_api_token: str | None
    apify_api_tokens: tuple[str, ...]
    apify_rate_limit_cooldown_seconds: int
    ingestion_sources_file: str
    ingestion_sources_json: str
    ingestion_archive_dir: str | None
    ingestion_archive_mode: str
    ingestion_spool_path: str
    ingestion_kafka_retries: int
    ingestion_kafka_retry_backoff_seconds: float
    text_analysis_enabled: bool
    ner_enabled: bool
    entity_linking_tier1_enabled: bool
    ner_model_name: str
    phase_b_model_dir: str
    crisis_threshold_default: float
    crisis_threshold_sensitive: float
    duplicate_detection_enabled: bool
    duplicate_similarity_threshold: float
    duplicate_lookback_hours: int
    alert_min_level: int
    alert_cooldown_minutes: int
    alert_webhook_url: str | None
    brand_discovery_enabled: bool
    brand_discovery_min_mentions: int
    brand_discovery_min_posts: int
    brand_auto_register_enabled: bool
    brand_auto_register_min_confidence: float
    brand_registry_refresh_seconds: int
    enrichment_llm_provider: str
    enrichment_llm_api_key: str | None
    enrichment_llm_api_url: str | None
    enrichment_llm_model: str

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read environment variables and apply application defaults."""
        return cls(
            app_name=os.getenv("APP_NAME", "realtime-reputation-crisis-monitoring"),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            kafka_bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
            kafka_raw_topic=os.getenv("KAFKA_RAW_TOPIC", "raw_mentions"),
            kafka_dead_letter_topic=os.getenv("KAFKA_DEAD_LETTER_TOPIC", "dead_letter"),
            kafka_alerts_topic=os.getenv("KAFKA_ALERTS_TOPIC", "alerts"),
            kafka_consumer_group=os.getenv(
                "KAFKA_CONSUMER_GROUP", "reputation-spark-consumer"
            ).strip(),
            spark_master=os.getenv("SPARK_MASTER", "local[*]"),
            spark_checkpoint_location=os.getenv(
                "SPARK_CHECKPOINT_LOCATION", "data/checkpoints/entity-linking"
            ),
            spark_kafka_starting_offsets=os.getenv("SPARK_KAFKA_STARTING_OFFSETS", "latest"),
            spark_trigger_interval_seconds=int(os.getenv("SPARK_TRIGGER_INTERVAL_SECONDS", "15")),
            spark_max_offsets_per_trigger=int(os.getenv("SPARK_MAX_OFFSETS_PER_TRIGGER", "1000")),
            postgres_host=os.getenv("POSTGRES_HOST", "localhost"),
            postgres_port=int(os.getenv("POSTGRES_PORT", "5432")),
            postgres_db=os.getenv("POSTGRES_DB", "brand_monitor"),
            postgres_user=os.getenv("POSTGRES_USER", "postgres"),
            postgres_password=os.getenv("POSTGRES_PASSWORD", "postgres"),
            database_url=os.getenv("DATABASE_URL") or None,
            dashboard_url=os.getenv("DASHBOARD_URL", "http://localhost:8501"),
            streamlit_port=int(os.getenv("STREAMLIT_PORT", "8501")),
            apify_api_token=os.getenv("APIFY_API_TOKEN") or None,
            apify_api_tokens=_parse_token_list(
                os.getenv("APIFY_API_TOKEN"),
                os.getenv("APIFY_API_TOKENS"),
            ),
            apify_rate_limit_cooldown_seconds=int(
                os.getenv("APIFY_RATE_LIMIT_COOLDOWN_SECONDS", "300")
            ),
            ingestion_sources_file=os.getenv(
                "INGESTION_SOURCES_FILE", "configs/ingestion_sources.json"
            ).strip(),
            ingestion_sources_json=os.getenv("INGESTION_SOURCES_JSON", "").strip(),
            ingestion_archive_dir=os.getenv("INGESTION_ARCHIVE_DIR", "").strip() or None,
            ingestion_archive_mode=os.getenv("INGESTION_ARCHIVE_MODE", "normalized").strip().lower(),
            ingestion_spool_path=os.getenv("INGESTION_SPOOL_PATH", "data/ingestion/kafka_spool.sqlite3"),
            ingestion_kafka_retries=int(os.getenv("INGESTION_KAFKA_RETRIES", "3")),
            ingestion_kafka_retry_backoff_seconds=float(
                os.getenv("INGESTION_KAFKA_RETRY_BACKOFF_SECONDS", "1")
            ),
            text_analysis_enabled=os.getenv("TEXT_ANALYSIS_ENABLED", "true").strip().lower()
            not in {"0", "false", "no", "off"},
            ner_enabled=os.getenv("NER_ENABLED", "true").strip().lower()
            not in {"0", "false", "no", "off"},
            entity_linking_tier1_enabled=os.getenv("ENTITY_LINKING_TIER1_ENABLED", "true")
            .strip()
            .lower()
            not in {"0", "false", "no", "off"},
            ner_model_name=os.getenv(
                "NER_MODEL_NAME", "Davlan/xlm-roberta-base-ner-hrl"
            ).strip(),
            phase_b_model_dir=os.getenv("PHASE_B_MODEL_DIR", "models/phase_b_domain"),
            crisis_threshold_default=float(
                os.getenv("CRISIS_THRESHOLD_DEFAULT", "0.50")
            ),
            crisis_threshold_sensitive=float(
                os.getenv("CRISIS_THRESHOLD_SENSITIVE", "0.35")
            ),
            duplicate_detection_enabled=os.getenv(
                "DUPLICATE_DETECTION_ENABLED", "true"
            )
            .strip()
            .lower()
            not in {"0", "false", "no", "off"},
            duplicate_similarity_threshold=float(
                os.getenv("DUPLICATE_SIMILARITY_THRESHOLD", "0.70")
            ),
            duplicate_lookback_hours=int(
                os.getenv("DUPLICATE_LOOKBACK_HOURS", "24")
            ),
            alert_min_level=int(os.getenv("ALERT_MIN_LEVEL", "1")),
            alert_cooldown_minutes=int(os.getenv("ALERT_COOLDOWN_MINUTES", "60")),
            alert_webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
            brand_discovery_enabled=os.getenv("BRAND_DISCOVERY_ENABLED", "true")
            .strip()
            .lower()
            not in {"0", "false", "no", "off"},
            brand_discovery_min_mentions=int(
                os.getenv("BRAND_DISCOVERY_MIN_MENTIONS", "3")
            ),
            brand_discovery_min_posts=int(os.getenv("BRAND_DISCOVERY_MIN_POSTS", "2")),
            brand_auto_register_enabled=os.getenv(
                "BRAND_AUTO_REGISTER_ENABLED", "true"
            )
            .strip()
            .lower()
            not in {"0", "false", "no", "off"},
            brand_auto_register_min_confidence=float(
                os.getenv("BRAND_AUTO_REGISTER_MIN_CONFIDENCE", "0.85")
            ),
            brand_registry_refresh_seconds=int(
                os.getenv("BRAND_REGISTRY_REFRESH_SECONDS", "300")
            ),
            enrichment_llm_provider=os.getenv("ENRICHMENT_LLM_PROVIDER", "gemini")
            .strip()
            .lower(),
            enrichment_llm_api_key=os.getenv("ENRICHMENT_LLM_API_KEY") or None,
            enrichment_llm_api_url=os.getenv("ENRICHMENT_LLM_API_URL") or None,
            enrichment_llm_model=os.getenv(
                "ENRICHMENT_LLM_MODEL", "gemini-3.5-flash-lite"
            ).strip(),
        )


# Importing this module provides one consistent configuration snapshot for the process.
settings = Settings.from_environment()
