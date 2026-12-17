#!/usr/bin/env python3
"""Build the Grafana dashboard JSON for this project from Python definitions.

Grafana has no Python runtime: dashboards are JSON documents.  This script keeps
the dashboard definition in Python (typed helpers, shared constants, reusable
SQL), emits the JSON that Grafana provisioning loads from
``configs/grafana/dashboards/`` and can optionally push it to a running Grafana
through the HTTP API.

Usage
-----
    # Regenerate configs/grafana/dashboards/reputation-overview.json
    python scripts/build_grafana_dashboard.py

    # CI guard: fail if the committed JSON is stale
    python scripts/build_grafana_dashboard.py --check

Only the standard library is used, so the script also runs on the host venv and
inside a slim container.  The Grafana HTTP API is intentionally not used: an
API update of a file-provisioned dashboard detaches it from provisioning, so
the JSON file plus the provider in ``configs/grafana/provisioning`` is the only
supported workflow.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "configs" / "grafana" / "dashboards" / "reputation-overview.json"

DASHBOARD_UID = "reputation-overview"
DASHBOARD_TITLE = "Reputation & Crisis Monitoring"

# Datasource uid defined in configs/grafana/provisioning/datasources/timescaledb.yml
DS = {"type": "postgres", "uid": "timescaledb"}

# All panels filter by the selected brand. $brand is "%" for the "All" option,
# which makes the LIKE pattern match every brand.
BRAND_FILTER = "brand_id LIKE '$brand'"

Colour = str
Step = Tuple[Colour, Optional[float]]


# ---------------------------------------------------------------------------
# Small Grafana JSON builders
# ---------------------------------------------------------------------------
def target(sql: str, fmt: str = "time_series", ref_id: str = "A") -> List[Dict[str, Any]]:
    return [
        {
            "refId": ref_id,
            "datasource": DS,
            "editorMode": "code",
            "format": fmt,
            "rawQuery": True,
            "rawSql": sql.strip(),
        }
    ]


def thresholds(steps: Sequence[Step]) -> Dict[str, Any]:
    return {
        "mode": "absolute",
        "steps": [{"color": colour, "value": value} for colour, value in steps],
    }


def grid(x: int, y: int, w: int, h: int) -> Dict[str, int]:
    return {"x": x, "y": y, "w": w, "h": h}


def stat(
    title: str,
    sql: str,
    position: Dict[str, int],
    *,
    unit: str = "short",
    steps: Sequence[Step] = (("green", None),),
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "unit": unit,
        "decimals": 0,
        "color": {"mode": "thresholds"},
        "thresholds": thresholds(steps),
    }
    if minimum is not None:
        defaults["min"] = minimum
    if maximum is not None:
        defaults["max"] = maximum
    return {
        "type": "stat",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": position,
        "targets": target(sql, "table"),
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "colorMode": "value",
            "graphMode": "area",
            "justifyMode": "auto",
            "orientation": "auto",
            "textMode": "auto",
        },
    }


def gauge(
    title: str,
    sql: str,
    position: Dict[str, int],
    *,
    steps: Sequence[Step],
    unit: str = "none",
    minimum: float = 0,
    maximum: float = 100,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "type": "gauge",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": position,
        "targets": target(sql, "table"),
        "fieldConfig": {
            "defaults": {
                "unit": unit,
                "decimals": 1,
                "min": minimum,
                "max": maximum,
                "color": {"mode": "thresholds"},
                "thresholds": thresholds(steps),
            },
            "overrides": [],
        },
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "showThresholdLabels": False,
            "showThresholdMarkers": True,
            "orientation": "auto",
            "sizing": "auto",
        },
    }


def timeseries(
    title: str,
    sql: str,
    position: Dict[str, int],
    *,
    unit: str = "none",
    steps: Optional[Sequence[Step]] = None,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    overrides: Optional[List[Dict[str, Any]]] = None,
    description: Optional[str] = None,
    fill_opacity: int = 10,
    draw_style: str = "line",
) -> Dict[str, Any]:
    custom: Dict[str, Any] = {
        "drawStyle": draw_style,
        "lineInterpolation": "smooth",
        "lineWidth": 2,
        "fillOpacity": fill_opacity,
        "showPoints": "never",
        "spanNulls": True,
        "axisPlacement": "auto",
        "axisLabel": "",
        "scaleDistribution": {"type": "linear"},
        "stacking": {"mode": "none", "group": "A"},
        "hideFrom": {"legend": False, "tooltip": False, "viz": False},
        "thresholdsStyle": {"mode": "dashed" if steps else "off"},
    }
    defaults: Dict[str, Any] = {
        "unit": unit,
        "decimals": 1,
        "color": {"mode": "palette-classic"},
        "custom": custom,
    }
    if steps:
        defaults["thresholds"] = thresholds(steps)
    if minimum is not None:
        defaults["min"] = minimum
    if maximum is not None:
        defaults["max"] = maximum
    return {
        "type": "timeseries",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": position,
        "targets": target(sql, "time_series"),
        "fieldConfig": {"defaults": defaults, "overrides": overrides or []},
        "options": {
            "legend": {
                "displayMode": "table",
                "placement": "bottom",
                "showLegend": True,
                "calcs": ["mean", "max", "lastNotNull"],
            },
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
    }


def pie(
    title: str,
    sql: str,
    position: Dict[str, int],
    *,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "type": "piechart",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": position,
        "targets": target(sql, "table"),
        "fieldConfig": {
            "defaults": {
                "unit": "short",
                "color": {"mode": "palette-classic"},
                "custom": {"hideFrom": {"legend": False, "tooltip": False, "viz": False}},
            },
            "overrides": [],
        },
        "options": {
            "pieType": "donut",
            "displayLabels": ["name", "percent"],
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "legend": {
                "displayMode": "table",
                "placement": "right",
                "showLegend": True,
                "values": ["value", "percent"],
            },
            "tooltip": {"mode": "single", "sort": "none"},
        },
    }


def bargauge(
    title: str,
    sql: str,
    position: Dict[str, int],
    *,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "type": "bargauge",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": position,
        "targets": target(sql, "table"),
        "fieldConfig": {
            "defaults": {
                "unit": "short",
                "decimals": 0,
                "color": {"mode": "continuous-GrYlRd"},
                "custom": {"hideFrom": {"legend": False, "tooltip": False, "viz": False}},
            },
            "overrides": [],
        },
        "options": {
            "orientation": "horizontal",
            "displayMode": "gradient",
            "showUnfilled": True,
            "valueMode": "color",
            "namePlacement": "auto",
            "sizing": "auto",
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
        },
    }


def table(
    title: str,
    sql: str,
    position: Dict[str, int],
    *,
    overrides: Optional[List[Dict[str, Any]]] = None,
    sort_by: Optional[List[Dict[str, Any]]] = None,
    description: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "type": "table",
        "title": title,
        "description": description,
        "datasource": DS,
        "gridPos": position,
        "targets": target(sql, "table"),
        "fieldConfig": {
            "defaults": {
                "unit": "short",
                "color": {"mode": "thresholds"},
                "thresholds": thresholds((("green", None),)),
                "custom": {
                    "align": "auto",
                    "cellOptions": {"type": "auto"},
                    "inspect": False,
                    "filterable": True,
                },
            },
            "overrides": overrides or [],
        },
        "options": {
            "showHeader": True,
            "cellHeight": "sm",
            "footer": {"show": False, "reducer": ["sum"], "countRows": False, "fields": ""},
            "sortBy": sort_by or [],
        },
    }


def text_panel(content: str, position: Dict[str, int], title: str = "") -> Dict[str, Any]:
    return {
        "type": "text",
        "title": title,
        "gridPos": position,
        "options": {"mode": "markdown", "code": {"language": "plaintext", "showLineNumbers": False}},
        "transparent": False,
    }


# ---------------------------------------------------------------------------
# Dashboard definition
# ---------------------------------------------------------------------------
def build_dashboard() -> Dict[str, Any]:
    brand_variable = {
        "current": {"selected": True, "text": ["All"], "value": ["$__all"]},
        "datasource": DS,
        "definition": "SELECT brand_id FROM brand_registry WHERE is_active ORDER BY brand_id",
        "includeAll": True,
        "label": "Thương hiệu",
        "multi": False,
        "name": "brand",
        "options": [],
        "query": "SELECT brand_id FROM brand_registry WHERE is_active ORDER BY brand_id",
        "refresh": 1,
        "regex": "",
        "skipUrlSync": False,
        "sort": 1,
        "type": "query",
        "allValue": "%",
    }

    panels: List[Dict[str, Any]] = [
        stat(
            "Bài đã chấm điểm",
            f"""
            SELECT count(*) AS "value"
            FROM posts_scored
            WHERE $__timeFilter(created_at) AND {BRAND_FILTER}
            """,
            grid(0, 0, 6, 4),
            description="Số dòng posts_scored trong khoảng thời gian đã chọn.",
        ),
        stat(
            "Bài rủi ro cao (CRS ≥ 70)",
            f"""
            SELECT count(*) FILTER (WHERE crs >= 70) AS "value"
            FROM posts_scored
            WHERE $__timeFilter(created_at) AND {BRAND_FILTER}
            """,
            grid(6, 0, 6, 4),
            steps=(("green", None), ("red", 1)),
            description="Bài có Crisis Risk Score từ 70 trở lên (is_high_risk).",
        ),
        stat(
            "CRS trung bình",
            f"""
            SELECT round(avg(crs)::numeric, 1) AS "value"
            FROM posts_scored
            WHERE $__timeFilter(created_at) AND {BRAND_FILTER}
            """,
            grid(12, 0, 6, 4),
            steps=(("green", None), ("yellow", 40), ("red", 70), ("purple", 85)),
            minimum=0,
            maximum=100,
            description="Điểm rủi ro trung bình của các bài đã liên kết thương hiệu.",
        ),
        stat(
            "Tỷ lệ tiêu cực",
            f"""
            SELECT round(
                100.0 * avg(
                    CASE WHEN sentiment_label = 'negative' THEN 1.0 ELSE 0.0 END
                ), 1
            ) AS "value"
            FROM posts_scored
            WHERE $__timeFilter(created_at) AND {BRAND_FILTER}
            """,
            grid(18, 0, 6, 4),
            unit="percent",
            steps=(("green", None), ("yellow", 30), ("red", 50)),
            minimum=0,
            maximum=100,
        ),
        gauge(
            "BCI hiện tại (cửa sổ 5m)",
            f"""
            SELECT max(bci) AS "BCI"
            FROM brand_metrics
            WHERE window_size = '5m'
              AND $__timeFilter(window_start)
              AND {BRAND_FILTER}
            """,
            grid(0, 4, 6, 7),
            steps=(
                ("green", None),
                ("yellow", 25),
                ("orange", 50),
                ("red", 70),
                ("purple", 85),
            ),
            description=(
                "Brand Crisis Index theo docs/system_components.md (0-24 bình thường, "
                "25-49 theo dõi, 50-69 chú ý, 70-84 nghiêm trọng, 85-100 khẩn cấp). "
                "Bảng brand_metrics sẽ trống cho tới khi BCI window aggregation được bật."
            ),
        ),
        timeseries(
            "BCI theo thương hiệu",
            f"""
            SELECT
                $__timeGroupAlias(window_start, '1h'),
                brand_id AS metric,
                max(bci) AS "BCI"
            FROM brand_metrics
            WHERE window_size = '5m'
              AND $__timeFilter(window_start)
              AND {BRAND_FILTER}
            GROUP BY 1, 2
            ORDER BY 1
            """,
            grid(6, 4, 12, 7),
            steps=(("red", 50), ("purple", 70)),
            minimum=0,
            maximum=100,
            description="BCI lớn nhất theo giờ. Panel trống nếu chưa có brand_metrics.",
        ),
        stat(
            "Độ trễ pipeline p95",
            """
            SELECT round(
                percentile_cont(0.95) WITHIN GROUP (
                    ORDER BY EXTRACT(EPOCH FROM (s.scored_at - r.scraped_at))
                )::numeric, 1
            ) AS "value"
            FROM posts_scored s
            JOIN raw_posts r ON r.post_id = s.post_id
            WHERE $__timeFilter(s.created_at)
            """,
            grid(18, 4, 3, 7),
            unit="s",
            steps=(("green", None), ("yellow", 60), ("red", 120)),
            description="scored_at - scraped_at, mục tiêu ≤ 60 giây (p95).",
        ),
        stat(
            "Cảnh báo đang mở",
            f"""
            SELECT count(*) AS "value"
            FROM alerts
            WHERE status = 'open'
              AND $__timeFilter(created_at)
              AND {BRAND_FILTER}
            """,
            grid(21, 4, 3, 7),
            steps=(("green", None), ("red", 1)),
            description="Số cảnh báo trạng thái open. Bảng alerts trống nếu chưa bật alert dispatch.",
        ),
        timeseries(
            "CRS trung bình theo thương hiệu",
            f"""
            SELECT
                $__timeGroupAlias(created_at, '1h'),
                brand_id AS metric,
                round(avg(crs)::numeric, 1) AS "CRS trung bình"
            FROM posts_scored
            WHERE $__timeFilter(created_at)
              AND {BRAND_FILTER}
            GROUP BY 1, 2
            ORDER BY 1
            """,
            grid(0, 11, 12, 8),
            minimum=0,
            maximum=100,
            fill_opacity=8,
            description="Xu hướng CRS theo giờ cho từng thương hiệu được liên kết.",
        ),
        timeseries(
            "Khối lượng bài & tỷ lệ tiêu cực",
            f"""
            SELECT
                $__timeGroupAlias(created_at, '1h'),
                count(*) AS "Số bài",
                round(
                    100.0 * avg(
                        CASE WHEN sentiment_label = 'negative' THEN 1.0 ELSE 0.0 END
                    ), 1
                ) AS "Tỷ lệ tiêu cực"
            FROM posts_scored
            WHERE $__timeFilter(created_at)
              AND {BRAND_FILTER}
            GROUP BY 1
            ORDER BY 1
            """,
            grid(12, 11, 12, 8),
            unit="short",
            overrides=[
                {
                    "matcher": {"id": "byName", "options": "Tỷ lệ tiêu cực"},
                    "properties": [
                        {"id": "unit", "value": "percent"},
                        {"id": "min", "value": 0},
                        {"id": "max", "value": 100},
                        {"id": "custom.axisPlacement", "value": "right"},
                        {"id": "custom.drawStyle", "value": "line"},
                        {"id": "custom.fillOpacity", "value": 0},
                        {"id": "color", "value": {"mode": "fixed", "fixedColor": "red"}},
                    ],
                },
                {
                    "matcher": {"id": "byName", "options": "Số bài"},
                    "properties": [
                        {"id": "custom.drawStyle", "value": "bars"},
                        {"id": "custom.fillOpacity", "value": 35},
                        {"id": "color", "value": {"mode": "fixed", "fixedColor": "blue"}},
                    ],
                },
            ],
            description=(
                "Hai trục: khối lượng bài (cột) và tỷ lệ bài tiêu cực (đường). "
                "Giúp phân biệt đợt bùng nổ thảo luận bình thường với khủng hoảng tiêu cực."
            ),
        ),
        bargauge(
            "Phân bố loại khủng hoảng",
            f"""
            SELECT crisis->>'type' AS metric, count(*) AS value
            FROM posts_scored
            CROSS JOIN LATERAL jsonb_array_elements(crisis_type) AS crisis
            WHERE $__timeFilter(created_at)
              AND {BRAND_FILTER}
            GROUP BY 1
            ORDER BY 2 DESC
            LIMIT 10
            """,
            grid(0, 19, 8, 8),
            description="crisis_type là JSONB array [{type, prob, weight}] do Phase-B sinh ra.",
        ),
        pie(
            "Phân bố sắc thái",
            f"""
            SELECT sentiment_label AS metric, count(*) AS value
            FROM posts_scored
            WHERE $__timeFilter(created_at)
              AND {BRAND_FILTER}
            GROUP BY 1
            ORDER BY 2 DESC
            """,
            grid(8, 19, 8, 8),
        ),
        table(
            "Cảnh báo gần đây",
            f"""
            SELECT
                created_at AS "Thời gian",
                brand_id AS "Thương hiệu",
                level AS "Cấp",
                bci AS "BCI",
                top_crisis_type AS "Loại chính",
                status AS "Trạng thái",
                summary AS "Tóm tắt"
            FROM alerts
            WHERE $__timeFilter(created_at)
              AND {BRAND_FILTER}
            ORDER BY created_at DESC
            LIMIT 20
            """,
            grid(16, 19, 8, 8),
            sort_by=[{"displayName": "Thời gian", "desc": True}],
            description="Bảng alerts; trống nếu alert dispatcher chưa được triển khai.",
        ),
        table(
            "Bài viết rủi ro cao nhất (CRS ≥ 70)",
            f"""
            SELECT
                s.created_at AS "Thời gian",
                s.brand_id AS "Thương hiệu",
                s.platform AS "Nền tảng",
                s.crs AS "CRS",
                s.sentiment_label AS "Sắc thái",
                s.crisis_type->0->>'type' AS "Loại khủng hoảng",
                left(r.text, 140) AS "Nội dung",
                s.url AS "URL"
            FROM posts_scored s
            JOIN raw_posts r ON r.post_id = s.post_id
            WHERE $__timeFilter(s.created_at)
              AND s.brand_id LIKE '$brand'
              AND s.crs >= 70
            ORDER BY s.crs DESC, s.created_at DESC
            LIMIT 50
            """,
            grid(0, 27, 24, 9),
            overrides=[
                {
                    "matcher": {"id": "byName", "options": "CRS"},
                    "properties": [
                        {
                            "id": "custom.cellOptions",
                            "value": {"type": "color-background", "mode": "gradient"},
                        },
                        {
                            "id": "thresholds",
                            "value": thresholds(
                                (("green", None), ("yellow", 40), ("red", 70), ("purple", 85))
                            ),
                        },
                    ],
                },
                {
                    "matcher": {"id": "byName", "options": "URL"},
                    "properties": [
                        {
                            "id": "links",
                            "value": [{"title": "Mở bài viết", "url": "", "targetBlank": True}],
                        },
                    ],
                },
            ],
            sort_by=[{"displayName": "CRS", "desc": True}],
            description="Click vào URL để mở bài gốc. Dữ liệu lấy từ posts_scored JOIN raw_posts.",
        ),
        bargauge(
            "Phân bố khía cạnh (Aspect)",
            f"""
            SELECT (asp->>'aspect') || ' [' || (asp->>'sentiment') || ']' AS metric, count(*) AS value
            FROM posts_scored
            CROSS JOIN LATERAL jsonb_array_elements(aspects) AS asp
            WHERE $__timeFilter(created_at)
              AND {BRAND_FILTER}
            GROUP BY 1
            ORDER BY 2 DESC
            LIMIT 12
            """,
            grid(0, 36, 12, 8),
            description="Khía cạnh và sắc thái trích xuất bởi AspectExtractor (ABSA) theo từng thương hiệu.",
        ),
        bargauge(
            "Chủ đề nổi bật (Top Topics)",
            f"""
            SELECT t->>'topic' AS metric, count(*) AS value
            FROM posts_scored
            CROSS JOIN LATERAL jsonb_array_elements(topics) AS t
            WHERE $__timeFilter(created_at)
              AND {BRAND_FILTER}
            GROUP BY 1
            ORDER BY 2 DESC
            LIMIT 12
            """,
            grid(12, 36, 12, 8),
            description="Chủ đề trích xuất thời gian thực (hashtag, taxonomy, aspect và TF-IDF keyphrase).",
        ),
        text_panel(
            "### Dashboard as code\n"
            "File JSON này được sinh bởi `scripts/build_grafana_dashboard.py`; "
            "sửa Python rồi chạy lại script, không sửa JSON bằng tay.\n\n"
            "- Datasource và dashboard provider được nạp tự động qua "
            "`configs/grafana/provisioning/`.\n"
            "- Dữ liệu mẫu trong `data/samples/` có timestamp trải từ 2007 đến 2026, "
            "nên mặc định time range là **1 năm**; hãy chỉnh về `now-24h` khi chạy dữ liệu thật.\n"
            "- Panel BCI và Cảnh báo được cập nhật tự động cuối mỗi Spark micro-batch.",
            grid(0, 44, 24, 4),
            title="Ghi chú",
        ),
    ]

    return {
        "annotations": {
            "list": [
                {
                    "builtIn": 1,
                    "datasource": {"type": "grafana", "uid": "-- Grafana --"},
                    "enable": True,
                    "hide": True,
                    "iconColor": "rgba(0, 211, 255, 1)",
                    "name": "Annotations & Alerts",
                    "type": "dashboard",
                }
            ]
        },
        "editable": True,
        "fiscalYearStartMonth": 0,
        "graphTooltip": 1,
        "id": None,
        "links": [],
        "panels": panels,
        "refresh": "10s",
        "schemaVersion": 39,
        "tags": ["reputation", "crisis", "timescaledb"],
        "templating": {"list": [brand_variable]},
        "time": {"from": "now-1y", "to": "now"},
        "timepicker": {},
        "timezone": "browser",
        "title": DASHBOARD_TITLE,
        "uid": DASHBOARD_UID,
        "version": 1,
        "weekStart": "",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def render() -> str:
    return json.dumps(build_dashboard(), ensure_ascii=False, indent=2) + "\n"


def write_dashboard(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 when the committed JSON differs from the generated output",
    )
    args = parser.parse_args(argv)

    if args.check:
        expected = render()
        actual = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        if expected != actual:
            print(f"stale dashboard: run python {Path(__file__).name}", file=sys.stderr)
            return 1
        print(f"up to date: {args.out.relative_to(ROOT)}")
        return 0

    write_dashboard(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
