"""Streamlit real-time Reputation & Crisis Monitoring dashboard.

Run locally:
    streamlit run src/dashboard/app.py --server.port 8501
"""

from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard.queries import (
    BCI_LEVEL_META,
    CRISIS_TYPE_LABELS,
    TIME_RANGE_HOURS,
    choose_time_bucket,
    compute_since,
    fetch_active_brands,
    fetch_alerts,
    fetch_bci_timeseries,
    fetch_brand_crs_summary,
    fetch_crisis_distribution,
    fetch_high_risk_posts,
    fetch_kpis,
    fetch_scored_posts_with_entities,
    fetch_sentiment_distribution,
    fetch_volume_and_neg_timeseries,
    format_crisis_type,
    open_connection,
    update_alert_feedback,
)

st.set_page_config(
    page_title="Reputation & Crisis Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_posts_and_entities_screen(
    conn,
    *,
    brand_filter: Optional[str],
    since,
) -> None:
    """Dedicated screen showing per-post scores and linked brands."""
    st.subheader("📝 Điểm số từng bài viết & Thương hiệu đã liên kết")

    f1, f2, f3, f4, f5, f6 = st.columns([1.0, 1.0, 1.3, 1.3, 1.1, 0.8])
    with f1:
        platform_filter = st.selectbox(
            "Nền tảng",
            options=["ALL", "facebook", "news", "reddit", "threads", "x"],
            format_func=lambda x: "Tất cả" if x == "ALL" else x,
        )
    with f2:
        sentiment_filter = st.selectbox(
            "Sắc thái",
            options=["ALL", "negative", "neutral", "positive"],
            format_func=lambda x: "Tất cả" if x == "ALL" else x,
        )
    with f3:
        standard_crisis_keys = [k for k in CRISIS_TYPE_LABELS if k not in {"other", "none"}]
        crisis_filter = st.selectbox(
            "Loại khủng hoảng",
            options=["ALL", *standard_crisis_keys],
            format_func=lambda x: "Tất cả" if x == "ALL" else format_crisis_type(x),
        )
    with f4:
        crs_range = st.slider("Khoảng điểm CRS", min_value=0, max_value=100, value=(0, 100), step=5)
    with f5:
        sort_by = st.selectbox(
            "Sắp xếp theo",
            options=["crs", "created_at", "link_confidence", "neg_prob"],
            format_func=lambda k: {
                "crs": "CRS cao nhất",
                "created_at": "Mới nhất",
                "link_confidence": "Link confidence cao nhất",
                "neg_prob": "Neg prob cao nhất",
            }[k],
        )
    with f6:
        row_limit = st.selectbox("Số dòng", options=[50, 100, 200, 500], index=2)

    search_text = st.text_input(
        "Tìm kiếm theo nội dung hoặc post_id",
        placeholder="Nhập từ khóa hoặc post_id...",
    )

    rows = fetch_scored_posts_with_entities(
        conn,
        brand_id=brand_filter,
        since=since,
        platform=None if platform_filter == "ALL" else platform_filter,
        sentiment=None if sentiment_filter == "ALL" else sentiment_filter,
        crisis_type=None if crisis_filter == "ALL" else crisis_filter,
        min_crs=float(crs_range[0]),
        max_crs=float(crs_range[1]),
        search_text=search_text,
        sort_by=sort_by,
        limit=int(row_limit),
    )

    if not rows:
        st.info("Không có bài viết nào khớp với bộ lọc hiện tại.")
        return

    unique_posts = len({r["post_id"] for r in rows})
    multi_brand_posts = len({r["post_id"] for r in rows if r["is_multi_brand"]})
    avg_crs = sum(r["crs"] for r in rows) / len(rows)
    avg_conf = sum(r["link_confidence"] for r in rows) / len(rows)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Số cặp (bài, thương hiệu)", f"{len(rows):,}")
    m2.metric("Số bài viết duy nhất", f"{unique_posts:,}")
    m3.metric("Bài nhắc đa thương hiệu", f"{multi_brand_posts:,}")
    m4.metric("CRS TB / Link Conf TB", f"{avg_crs:.1f}", delta=f"Conf {avg_conf:.2f}", delta_color="off")

    table_rows = [
        {
            "post_id": r["post_id"],
            "created_at": r["created_at"],
            "canonical_name": r["canonical_name"],
            "brand_id": r["brand_id"],
            "linked_brands": r["linked_brands"],
            "role": r["role"],
            "link_confidence": r["link_confidence"],
            "matched_mentions": r["matched_mentions"],
            "crs": r["crs"],
            "sentiment": r["sentiment"],
            "neg_prob": r["neg_prob"],
            "anger_prob": r["anger_prob"],
            "disgust_prob": r["disgust_prob"],
            "severity_topic": r["severity_topic"],
            "crisis_types": r["crisis_types"],
            "platform": r["platform"],
            "author": r["author"],
            "url": r["url"],
            "text_preview": r["text_preview"],
        }
        for r in rows
    ]
    df_posts = pd.DataFrame(table_rows)
    st.dataframe(
        df_posts,
        width="stretch",
        hide_index=True,
        column_config={
            "post_id": "Post ID",
            "created_at": st.column_config.DatetimeColumn("Thời gian đăng", format="YYYY-MM-DD HH:mm"),
            "canonical_name": "Thương hiệu",
            "brand_id": "Brand ID",
            "linked_brands": "Tất cả thương hiệu liên kết",
            "role": "Vai trò",
            "link_confidence": st.column_config.ProgressColumn(
                "Link Conf", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "matched_mentions": "Cụm từ khớp",
            "crs": st.column_config.ProgressColumn("CRS", min_value=0, max_value=100, format="%.1f"),
            "sentiment": "Sắc thái",
            "neg_prob": "Neg",
            "anger_prob": "Anger",
            "disgust_prob": "Disgust",
            "severity_topic": "Severity",
            "crisis_types": "Nhóm khủng hoảng",
            "platform": "Nền tảng",
            "author": "Tác giả",
            "url": st.column_config.LinkColumn("Link", display_text="Mở link"),
            "text_preview": "Nội dung",
        },
    )

    with st.expander("🔎 Xem chi tiết nội dung & toàn bộ thương hiệu liên kết của 1 bài viết", expanded=False):
        post_ids = list(dict.fromkeys(r["post_id"] for r in rows))
        chosen_pid = st.selectbox("Chọn Post ID", options=post_ids)
        post_matches = [r for r in rows if r["post_id"] == chosen_pid]
        if post_matches:
            first = post_matches[0]
            st.markdown(
                f"**Nền tảng:** `{first['platform']}` | **Tác giả:** `{first['author']}` | "
                f"**Thời gian:** `{first['created_at']}`"
            )
            if first["url"]:
                st.markdown(f"**URL:** {first['url']}")
            st.info(first["full_text"] or "(Không có nội dung)")

            brand_breakdown = [
                {
                    "brand_id": m["brand_id"],
                    "canonical_name": m["canonical_name"],
                    "role": m["role"],
                    "link_confidence": m["link_confidence"],
                    "matched_mentions": m["matched_mentions"],
                    "crs": m["crs"],
                    "sentiment": m["sentiment"],
                    "neg_prob": m["neg_prob"],
                    "anger_prob": m["anger_prob"],
                    "disgust_prob": m["disgust_prob"],
                    "severity_topic": m["severity_topic"],
                    "crisis_types": m["crisis_types"],
                }
                for m in post_matches
            ]
            st.caption("Chi tiết điểm số theo từng thương hiệu liên kết trong bài viết này:")
            st.dataframe(pd.DataFrame(brand_breakdown), width="stretch", hide_index=True)


def _render_dashboard() -> None:
    st.title("🛡️ Giám Sát Danh Tiếng & Khủng Hoảng Thời Gian Thực")
    st.caption("Dữ liệu trực tiếp từ PostgreSQL / TimescaleDB — Spark Structured Streaming + PhoBERT ONNX")

    try:
        conn = open_connection()
    except Exception as exc:
        st.error(
            "Không thể kết nối tới PostgreSQL / TimescaleDB. "
            "Hãy kiểm tra Docker (`docker compose up -d postgres`) và cấu hình `.env`.\n\n"
            f"Chi tiết: `{exc}`"
        )
        return

    try:
        brands = fetch_active_brands(conn)
        brand_options = {"ALL": "Tất cả thương hiệu"}
        for b in brands:
            brand_options[b["brand_id"]] = f"{b['canonical_name']} ({b['brand_id']})"

        with st.sidebar:
            st.header("Bộ lọc giám sát")
            selected_brand = st.selectbox(
                "Thương hiệu",
                options=list(brand_options.keys()),
                format_func=lambda k: brand_options[k],
            )
            selected_range = st.selectbox(
                "Khoảng thời gian",
                options=list(TIME_RANGE_HOURS.keys()),
                index=5,  # Default: 1 năm qua (hiển thị tốt cả dữ liệu mẫu lẫn live)
            )
            window_size = st.selectbox(
                "Cửa sổ BCI",
                options=["5m", "15m", "60m", "24h"],
                index=0,
            )
            min_crs = st.slider(
                "Ngưỡng CRS bài rủi ro cao",
                min_value=0,
                max_value=100,
                value=70,
                step=5,
            )
            auto_refresh_sec = st.selectbox(
                "Tự động làm mới",
                options=[0, 15, 30, 60],
                format_func=lambda s: "Tắt" if s == 0 else f"Mỗi {s} giây",
                index=0,
            )
            if st.button("🔄 Làm mới ngay", width="stretch"):
                st.rerun()

        since = compute_since(selected_range)
        bucket = choose_time_bucket(selected_range)
        brand_filter: Optional[str] = None if selected_brand == "ALL" else selected_brand

        active_screen = st.radio(
            "Màn hình hiển thị",
            options=[
                "📊 Tổng quan & Cảnh báo",
                "📝 Điểm bài viết & Thương hiệu liên kết",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

        if active_screen == "📝 Điểm bài viết & Thương hiệu liên kết":
            _render_posts_and_entities_screen(
                conn, brand_filter=brand_filter, since=since
            )
            if auto_refresh_sec > 0:
                time.sleep(auto_refresh_sec)
                st.rerun()
            return

        # ------------------------------------------------------------------
        # Row 1: KPI Cards
        # ------------------------------------------------------------------
        kpis = fetch_kpis(
            conn,
            brand_id=brand_filter,
            since=since,
            window_size=window_size,
        )
        level_label, level_color = BCI_LEVEL_META.get(
            kpis["current_level"], ("Bình thường", "#16a34a")
        )

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Bài đã chấm điểm", f"{kpis['total_scored']:,}")
        c2.metric("Bài rủi ro cao (≥70)", f"{kpis['high_risk_count']:,}")
        c3.metric("CRS trung bình", f"{kpis['avg_crs']:.1f}")
        c4.metric("Tỷ lệ tiêu cực", f"{kpis['neg_share']:.1f}%")
        c5.metric(
            f"BCI hiện tại ({window_size})",
            f"{kpis['current_bci']:.1f}",
            delta=f"Mức {kpis['current_level']} — {level_label.split(' ')[0]}",
            delta_color="off",
        )
        c6.metric(
            "Cảnh báo mở / Lag p95",
            f"{kpis['open_alerts']} mở",
            delta=f"{kpis['p95_lag_sec']:.1f}s p95",
            delta_color="off",
        )

        st.markdown(
            f"<div style='padding:6px 12px;border-left:5px solid {level_color};"
            f"background:rgba(128,128,128,0.08);border-radius:4px;margin-bottom:12px;'>"
            f"<strong>Trạng thái hiện tại:</strong> {level_label} "
            f"(BCI = <strong>{kpis['current_bci']:.1f}</strong> / 100)</div>",
            unsafe_allow_html=True,
        )

        # ------------------------------------------------------------------
        # Row 2: BCI Time-Series & Volume/Neg Share
        # ------------------------------------------------------------------
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader(f"📈 Diễn biến BCI theo thương hiệu ({window_size})")
            bci_rows = fetch_bci_timeseries(
                conn, brand_id=brand_filter, window_size=window_size, since=since
            )
            if bci_rows:
                df_bci = pd.DataFrame(bci_rows)
                fig_bci = px.line(
                    df_bci,
                    x="window_start",
                    y="bci",
                    color="brand_id",
                    markers=True,
                    labels={"window_start": "Thời gian", "bci": "BCI", "brand_id": "Thương hiệu"},
                )
                for y_val, color, label in [
                    (25, "#ca8a04", "Watch (25)"),
                    (50, "#ea580c", "Notice (50)"),
                    (70, "#dc2626", "Critical (70)"),
                    (85, "#7e22ce", "Emergency (85)"),
                ]:
                    fig_bci.add_hline(
                        y=y_val,
                        line_dash="dot",
                        line_color=color,
                        annotation_text=label,
                        annotation_position="top right",
                    )
                fig_bci.update_yaxes(range=[0, 105])
                fig_bci.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_bci, width="stretch")
            else:
                st.info("Chưa có dữ liệu `brand_metrics` trong khoảng thời gian đã chọn.")

        with col_right:
            st.subheader("📊 Khối lượng bài viết & Tỷ lệ tiêu cực")
            vol_rows = fetch_volume_and_neg_timeseries(
                conn, brand_id=brand_filter, since=since, bucket=bucket
            )
            if vol_rows:
                df_vol = pd.DataFrame(vol_rows)
                fig_vol = make_subplots(specs=[[{"secondary_y": True}]])
                fig_vol.add_trace(
                    go.Bar(
                        x=df_vol["ts_bucket"],
                        y=df_vol["volume"],
                        name="Số bài viết",
                        marker_color="#3b82f6",
                        opacity=0.75,
                    ),
                    secondary_y=False,
                )
                fig_vol.add_trace(
                    go.Scatter(
                        x=df_vol["ts_bucket"],
                        y=df_vol["neg_share"],
                        name="Tỷ lệ tiêu cực (%)",
                        mode="lines+markers",
                        line=dict(color="#dc2626", width=2),
                    ),
                    secondary_y=True,
                )
                fig_vol.update_yaxes(title_text="Số bài", secondary_y=False)
                fig_vol.update_yaxes(title_text="Tiêu cực (%)", range=[0, 105], secondary_y=True)
                fig_vol.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_vol, width="stretch")
            else:
                st.info("Chưa có dữ liệu `posts_scored` trong khoảng thời gian đã chọn.")

        # ------------------------------------------------------------------
        # Row 3: Brand CRS, Crisis Types, Sentiment
        # ------------------------------------------------------------------
        r3_c1, r3_c2, r3_c3 = st.columns([1.2, 1.2, 0.9])

        with r3_c1:
            st.subheader("🏷️ CRS trung bình theo thương hiệu")
            brand_crs = fetch_brand_crs_summary(conn, since=since)
            if brand_crs:
                df_bcrs = pd.DataFrame(brand_crs)
                fig_bcrs = px.bar(
                    df_bcrs,
                    x="brand_id",
                    y="avg_crs",
                    color="avg_crs",
                    color_continuous_scale=["#16a34a", "#eab308", "#dc2626"],
                    range_color=[0, 100],
                    hover_data=["posts", "max_crs", "high_risk"],
                    labels={"brand_id": "Thương hiệu", "avg_crs": "CRS TB"},
                )
                fig_bcrs.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
                st.plotly_chart(fig_bcrs, width="stretch")
            else:
                st.info("Chưa có dữ liệu theo thương hiệu.")

        with r3_c2:
            st.subheader("🔥 Phân bố loại khủng hoảng")
            crisis_rows = fetch_crisis_distribution(conn, brand_id=brand_filter, since=since)
            if crisis_rows:
                df_crisis = pd.DataFrame(crisis_rows)
                fig_crisis = px.bar(
                    df_crisis,
                    x="count",
                    y="crisis_label",
                    orientation="h",
                    labels={"count": "Số bài", "crisis_label": "Nhóm khủng hoảng"},
                    color_discrete_sequence=["#ea580c"],
                )
                fig_crisis.update_yaxes(categoryorder="total ascending")
                fig_crisis.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_crisis, width="stretch")
            else:
                st.info("Chưa ghi nhận nhãn khủng hoảng nào vượt ngưỡng.")

        with r3_c3:
            st.subheader("💬 Phân bố sắc thái")
            sent_rows = fetch_sentiment_distribution(conn, brand_id=brand_filter, since=since)
            if sent_rows:
                df_sent = pd.DataFrame(sent_rows)
                fig_sent = px.pie(
                    df_sent,
                    names="sentiment",
                    values="count",
                    hole=0.45,
                    color="sentiment",
                    color_discrete_map={
                        "negative": "#dc2626",
                        "neutral": "#64748b",
                        "positive": "#16a34a",
                    },
                )
                fig_sent.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_sent, width="stretch")
            else:
                st.info("Chưa có dữ liệu sắc thái.")

        # ------------------------------------------------------------------
        # Row 4: High-risk Posts Table
        # ------------------------------------------------------------------
        st.subheader(f"🚨 Bài viết rủi ro cao nhất (CRS ≥ {min_crs})")
        high_risk = fetch_high_risk_posts(
            conn, brand_id=brand_filter, since=since, min_crs=float(min_crs), limit=50
        )
        if high_risk:
            df_hr = pd.DataFrame(high_risk)
            st.dataframe(
                df_hr,
                width="stretch",
                hide_index=True,
                column_config={
                    "url": st.column_config.LinkColumn("Link bài viết", display_text="Mở link"),
                    "crs": st.column_config.ProgressColumn("CRS", min_value=0, max_value=100, format="%.1f"),
                    "created_at": st.column_config.DatetimeColumn("Thời gian đăng", format="YYYY-MM-DD HH:mm"),
                    "brand_id": "Thương hiệu",
                    "platform": "Kênh",
                    "sentiment": "Sắc thái",
                    "neg_prob": "Neg Prob",
                    "severity_topic": "Severity",
                    "author": "Tác giả",
                    "text_preview": "Nội dung",
                },
            )
        else:
            st.info(f"Không có bài viết nào đạt CRS ≥ {min_crs} trong bộ lọc hiện tại.")

        # ------------------------------------------------------------------
        # Row 5: Alerts & Human-in-the-Loop Feedback
        # ------------------------------------------------------------------
        st.subheader("🔔 Quản lý Cảnh báo & Phản hồi chuyên viên")
        alert_status_filter = st.radio(
            "Lọc trạng thái cảnh báo",
            options=["ALL", "open", "acknowledged", "investigating", "resolved", "false_alarm"],
            horizontal=True,
        )
        alerts = fetch_alerts(
            conn,
            brand_id=brand_filter,
            status=None if alert_status_filter == "ALL" else alert_status_filter,
            limit=50,
        )
        if alerts:
            df_alerts = pd.DataFrame(alerts)
            st.dataframe(
                df_alerts,
                width="stretch",
                hide_index=True,
                column_config={
                    "top_crisis_type": "Mã khủng hoảng",
                    "top_crisis_label": "Loại khủng hoảng chính",
                },
            )

            with st.expander("Cập nhật trạng thái / phản hồi cảnh báo (Human-in-the-Loop)"):
                alert_ids = [a["alert_id"] for a in alerts]
                with st.form("alert_feedback_form"):
                    chosen_id = st.selectbox("Chọn Alert ID", options=alert_ids)
                    new_status = st.selectbox(
                        "Trạng thái mới",
                        options=["acknowledged", "investigating", "resolved", "false_alarm", "open"],
                    )
                    ack_by = st.text_input("Người xử lý", value="analyst")
                    fb_choice = st.selectbox(
                        "Đánh giá độ chính xác cảnh báo",
                        options=["Không thay đổi", "Đúng (True)", "Báo động giả (False)"],
                    )
                    fb_notes = st.text_area("Ghi chú xử lý", placeholder="Ghi chú nguyên nhân / hành động...")
                    submitted = st.form_submit_button("Lưu cập nhật")
                    if submitted:
                        fb_val = None
                        if fb_choice == "Đúng (True)":
                            fb_val = True
                        elif fb_choice == "Báo động giả (False)":
                            fb_val = False
                        update_alert_feedback(
                            conn,
                            alert_id=chosen_id,
                            status=new_status,
                            acknowledged_by=ack_by.strip() or None,
                            feedback_correct=fb_val,
                            feedback_notes=fb_notes.strip() or None,
                        )
                        st.success(f"Đã cập nhật cảnh báo `{chosen_id}` → `{new_status}`.")
                        st.rerun()
        else:
            st.info("Chưa có cảnh báo nào khớp bộ lọc.")

        if auto_refresh_sec > 0:
            time.sleep(auto_refresh_sec)
            st.rerun()
    finally:
        conn.close()


if __name__ == "__main__":
    _render_dashboard()
