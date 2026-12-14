# Grafana Configuration

Grafana does not execute Python. Dashboards are JSON documents, so this project
keeps the dashboard definition in Python and generates the JSON that Grafana
provisions automatically.

## Layout

```
configs/grafana/
├── README.md
├── dashboards/
│   └── reputation-overview.json      # generated, do not edit by hand
└── provisioning/
    ├── datasources/
    │   └── timescaledb.yml           # PostgreSQL/TimescaleDB datasource
    └── dashboards/
        └── default.yml               # dashboard provider
```

`docker-compose.yml` mounts both directories read-only:

| Container path | Host path |
|---|---|
| `/etc/grafana/provisioning` | `./configs/grafana/provisioning` |
| `/var/lib/grafana/dashboards` | `./configs/grafana/dashboards` |

The datasource YAML reads `POSTGRES_DB`, `POSTGRES_USER` and
`POSTGRES_PASSWORD` from Grafana's environment, which compose passes through
from `.env`.

## Generate the dashboard

The source of truth is `scripts/build_grafana_dashboard.py` (standard library
only):

```powershell
# Regenerate JSON after editing panels/SQL in the Python script
python scripts/build_grafana_dashboard.py

# CI guard: fail when the committed JSON is stale
python scripts/build_grafana_dashboard.py --check
```

Grafana reloads provisioned dashboards every 30 seconds; no restart is needed
after regenerating the JSON. Restart the container (`docker compose restart
grafana`) after changing datasource or provider YAML.

Do not update the dashboard through the Grafana HTTP API or save it from the
UI: an API update turns the provisioned dashboard into a regular database
dashboard and it stops following this repository. Keep the Python file and the
generated JSON in sync instead.

## Panels

| Panel | Source |
|---|---|
| Bài đã chấm điểm / Bài rủi ro cao / CRS trung bình / Tỷ lệ tiêu cực | `posts_scored` |
| BCI hiện tại + BCI theo thương hiệu | `brand_metrics` (5m windows) |
| Độ trễ pipeline p95 | `posts_scored.scored_at - raw_posts.scraped_at` |
| Cảnh báo đang mở / Cảnh báo gần đây | `alerts` |
| CRS trung bình theo thương hiệu | `posts_scored` |
| Khối lượng bài & tỷ lệ tiêu cực | `posts_scored` (dual axis) |
| Phân bố loại khủng hoảng | `posts_scored.crisis_type` JSONB |
| Phân bố sắc thái | `posts_scored.sentiment_label` |
| Bài viết rủi ro cao nhất (CRS ≥ 70) | `posts_scored` joined with `raw_posts` |

All panels use the `brand` template variable and Grafana's
`$__timeFilter`/`$__timeGroupAlias` macros, so the time picker and brand filter
apply consistently.

## Notes

- Dashboard time range defaults to **last 1 year** because the bundled sample
  data spans 2007–2026 (`data/samples/news_ingestion_test.jsonl`). Switch to
  `now-24h` for live traffic.
- BCI (`brand_metrics`) and alert (`alerts`) panels are populated automatically at the end of each Spark micro-batch by `_run_bci_and_alerts` (`src/scoring/bci.py` and `src/alerts/dispatcher.py`). They stay empty only until at least one brand-linked post has been scored.
- To reset Grafana state (users, manually edited dashboards), remove the
  `grafana_data` volume: `docker compose down` then `docker volume rm
  <project>_grafana_data`, or `docker compose down -v` (also drops Postgres/Kafka).
