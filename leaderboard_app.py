from __future__ import annotations

import base64
import json
import os
import html
import re
from typing import Any, Dict, List, Tuple

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pandas.api.types import is_numeric_dtype

RESULTS_DIR = os.environ.get("JUA_LEADERBOARD_DIR", "leaderboard")
BENCHMARK_REGISTRY = os.environ.get("JUA_BENCHMARK_REGISTRY", "jua/benchmarks/registry.json")
ASSETS_DIR = os.environ.get("JUA_ASSETS_DIR", "assets")
UFCA_BRASAO = os.path.join(ASSETS_DIR, "ufca-brasao.png")
UFCA_LLMS_LOGO = os.path.join(ASSETS_DIR, "ufca-llms.png")

TABLE_CSS = """
.gradio-container {width: 100% !important; max-width: 1440px !important; margin-inline: auto !important; box-sizing: border-box; font-family: Inter, system-ui, sans-serif !important;}
#hero {padding: 12px 0 16px; border-bottom: 1px solid var(--border-color-primary); margin-bottom: 16px;}
#hero .eyebrow {color: #399064; letter-spacing: .16em; font-size: 12px; font-weight: 700;}
#hero h1 {font-size: clamp(30px, 4vw, 42px); letter-spacing: -.05em; margin: 8px 0; line-height: 1.1;}
#hero p {max-width: 720px; color: var(--body-text-color-subdued); font-size: 16px; line-height: 1.6;}
#hero nav {display: flex; gap: 20px; flex-wrap: wrap; margin-top: 20px;}
#hero a, #ranking_table a {color: #399064; text-decoration: none;}
#hero a:hover, #ranking_table a:hover {text-decoration: underline;}
#summary {display: flex; gap: 32px; flex-wrap: wrap; padding: 4px 0; color: var(--body-text-color-subdued);}
#summary strong {color: var(--body-text-color); font-size: 20px; margin-right: 6px;}
#ranking_filters {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 16px;}
#ranking_table {overflow: auto; border: 1px solid var(--border-color-primary); border-radius: 12px; max-height: 740px;}
#ranking_table table {width: 100%; border-collapse: separate; border-spacing: 0; font-size: 14px; font-variant-numeric: tabular-nums;}
#ranking_table th {position: sticky; top: 0; background: var(--background-fill-secondary); z-index: 2; font-size: 11px; text-transform: uppercase; letter-spacing: .05em;}
#ranking_table td, #ranking_table th {padding: 15px 16px; text-align: right; border: 0 !important; border-bottom: 1px solid var(--border-color-primary) !important; white-space: nowrap;}
#ranking_table td:nth-child(2), #ranking_table th:nth-child(2) {text-align: left; min-width: 250px; white-space: normal;}
#ranking_table tbody tr:hover {background: var(--background-fill-secondary);}
#ranking_table .score {font-weight: 700; color: #399064;}
#ranking_table .model-id {display: block; font-size: 11px; color: var(--body-text-color-subdued); margin-top: 4px; overflow-wrap: anywhere;}
#ranking_table .model-tags {display: inline-flex; gap: 5px; flex-wrap: wrap; margin-left: 8px; vertical-align: middle;}
#ranking_table .model-tag {font-size: 10px; font-weight: 600; line-height: 1.6; padding: 1px 7px; border-radius: 999px; border: 1px solid currentColor; white-space: nowrap;}
#ranking_table .tag-embeddings {color: #559fda; background: #559fda15;}
#ranking_table .tag-reranker {color: #ae83db; background: #ae83db15;}
#ranking_table .tag-lexical, #ranking_table .tag-sparse {color: #b68a35; background: #b68a3515;}
#ranking_table .tag-baseline {color: #808b9c; background: #808b9c15;}
#ranking_table .partial {color: var(--body-text-color-subdued);}
#ranking_table caption {text-align: left; padding: 16px; color: var(--body-text-color-subdued);}
#interactive_ranking .model-tags {display: inline-flex; gap: 5px; flex-wrap: wrap; margin-left: 8px; vertical-align: middle;}
#interactive_ranking .model-tag {font-size: 10px; font-weight: 600; line-height: 1.6; padding: 1px 7px; border-radius: 999px; border: 1px solid currentColor; white-space: nowrap;}
#interactive_ranking .tag-embeddings {color: #559fda; background: #559fda15;}
#interactive_ranking .tag-reranker {color: #ae83db; background: #ae83db15;}
#interactive_ranking .tag-lexical, #interactive_ranking .tag-sparse {color: #b68a35; background: #b68a3515;}
#interactive_ranking .tag-baseline {color: #808b9c; background: #808b9c15;}

#interactive_ranking .model-id {display:block; font-size:11px; opacity:.65; overflow-wrap:anywhere;}
"""


def _safe_listdir(path: str) -> List[str]:
    try:
        return sorted(os.listdir(path))
    except FileNotFoundError:
        return []


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _benchmark_url_map() -> Dict[str, str]:
    if not os.path.exists(BENCHMARK_REGISTRY):
        return {}
    try:
        data = _load_json(BENCHMARK_REGISTRY)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, list):
        return {}
    url_map: Dict[str, str] = {}
    for entry in data:
        name = entry.get("name")
        if not name:
            continue
        url = entry.get("url")
        if not url:
            hf_id = entry.get("hf_id")
            if hf_id:
                url = f"https://huggingface.co/datasets/{hf_id}"
        if url:
            url_map[name] = url
    return url_map


def _get_metric(metrics: Dict[str, Any], metric: str) -> float | None:
    metric = metric.lower()
    if "@" not in metric:
        return None

    name, at_k = metric.split("@", 1)
    key = name.lower()
    group = "precision" if key == "p" else key
    block = metrics.get(group) or metrics.get(group.upper())
    if isinstance(block, dict):
        return next((value for label, value in block.items() if label.casefold() == f"{key}@{at_k}"), None)
    return None


def _img_to_data_uri(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _model_approach(meta: Dict[str, Any]) -> str:
    details = meta.get("meta", {})
    explicit = details.get("approach")
    if explicit in {"decision", "lexical", "dense", "baseline", "sparse"}:
        return explicit
    types = details.get("model_type") or []
    if isinstance(types,str):
        types = [types]
    types = {t.lower() for t in types if isinstance(t,str)}
    adapter = str(meta.get("model", "")).lower()
    if "decision" in types or adapter.startswith(("rerank/jev/", "rerank/martelo/")):
        return "decision"
    if types & {"bm25", "lexical"}:
        return "lexical"
    if types & {"dense-retrieval", "embeddings", "embedding"} or adapter.startswith("rerank/dense/"):
        return "dense"
    if types & {"sparse-retrieval", "sparse"}:
        return "sparse"
    return "baseline" if "baseline" in types else "unspecified"


def _model_tags(meta: Dict[str, Any]) -> List[str]:
    kind = meta.get("kind")
    types = meta.get("meta", {}).get("model_type") or []
    if isinstance(types,str):
        types = [types]
    stage = "Reranking" if kind in ("rerank", "reranker") or "reranker" in types else "Retrieval"
    labels = {"decision":"Decision", "lexical":"Lexical", "dense":"Embeddings",
              "sparse":"Sparse", "baseline":"Baseline", "unspecified":"Unspecified"}
    return [stage, labels[_model_approach(meta)]]


def _collect_results(results_dir: str, metric: str = "ndcg@10") -> List[Dict[str, Any]]:
    rows = []
    for model_dir in _safe_listdir(results_dir):
        model_path = os.path.join(results_dir, model_dir)
        if not os.path.isdir(model_path):
            continue

        meta_path = os.path.join(model_path, "model_meta.json")
        meta = _load_json(meta_path) if os.path.exists(meta_path) else {}
        model_name = meta.get("meta", {}).get("name") or meta.get("model") or model_dir
        model_short_name = meta.get("meta", {}).get("short_name")
        model_url = meta.get("meta", {}).get("url")
        model_kind = meta.get("kind")
        if not model_kind:
            meta_type = meta.get("meta", {}).get("model_type")
            if isinstance(meta_type, list):
                model_kind = "reranker" if "reranker" in meta_type else "retrieval"
            elif isinstance(meta_type, str):
                model_kind = meta_type
        if model_kind == "rerank":
            model_kind = "reranker"

        for fname in _safe_listdir(model_path):
            if not fname.endswith(".json"):
                continue
            if fname.endswith("_results.json") or fname == "model_meta.json":
                continue
            task_path = os.path.join(model_path, fname)
            payload = _load_json(task_path)
            metrics = payload.get("metrics", {})
            task_name = payload.get("task") or fname.replace(".json", "")
            ndcg10 = _get_metric(metrics, metric)

            rows.append(
                {
                    "model_id": model_dir,
                    "model": model_name,
                    "model_short_name": model_short_name,
                    "model_url": model_url,
                    "benchmark": task_name,
                    "ndcg@10": ndcg10,
                    "generated_at": payload.get("generated_at"),
                    "model_kind": model_kind,
                    "model_tags": _model_tags(meta),
                    "model_approach": _model_approach(meta),
                }
            )
    return rows


def _available_benchmarks(rows: List[Dict[str, Any]]) -> List[str]:
    return sorted({r["benchmark"] for r in rows})


def _display_benchmark(name: str, url_map: Dict[str, str] | None = None) -> str:
    if name.endswith("Retrieval"):
        name = name[:-9]
    name = name.replace("RFCorpus", "RF Corpus")
    if url_map:
        url = url_map.get(f"{name}Retrieval") or url_map.get(name)
        if url:
            return f"[{name}]({url})"
    return name


def _pivot(rows: List[Dict[str, Any]], benchmarks: List[str]) -> List[Dict[str, Any]]:
    by_model: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        model_id = r["model_id"]
        model_name = r["model"]
        model_short_name = r.get("model_short_name")
        model_url = r.get("model_url")
        by_model.setdefault(
            model_id,
            {"model": model_name, "model_short_name": model_short_name, "model_url": model_url,
             "model_tags": r.get("model_tags", [])},
        )
        by_model[model_id][r["benchmark"]] = r.get("ndcg@10")

    pivot = []
    for _model_id, data in by_model.items():
        values = [data.get(b) for b in benchmarks]
        valid = [v for v in values if isinstance(v, (int, float))]
        overall = sum(valid) / len(valid) if valid else None
        data["overall"] = overall
        pivot.append(data)
    return pivot


def _get_column_widths(df: pd.DataFrame) -> list[str]:
    def _display_text(value: Any) -> str:
        text = str(value)
        # Dataframe cells may be markdown links like [label](url).
        # Width should consider only the visible label.
        match = re.fullmatch(r"\[([^\]]+)\]\([^)]+\)", text)
        if match:
            return match.group(1)
        return text

    widths = []
    for column_name in df.columns:
        column_word_lengths = [len(word) for word in str(column_name).split()]
        if is_numeric_dtype(df[column_name]):
            value_lengths = [len(f"{value:.2f}") for value in df[column_name]]
        else:
            value_lengths = [len(_display_text(value)) for value in df[column_name]]
        max_length = max(max(column_word_lengths), max(value_lengths))
        n_pixels = 25 + (max_length * 10)
        widths.append(f"{n_pixels}px")
    return widths


def _create_light_green_cmap():
    cmap = plt.get_cmap("Greens")
    num_colors = 256
    half_colors = np.linspace(0, 0.5, num_colors)
    half_cmap = [cmap(val) for val in half_colors]
    return LinearSegmentedColormap.from_list("LightGreens", half_cmap, N=256)
def build_table_df(selected_benchmarks: List[str], order_metric: str, kind_filter: str) -> Tuple[pd.DataFrame, List[str]]:
    rows = _collect_results(RESULTS_DIR)
    if kind_filter != "all":
        rows = [r for r in rows if r.get("model_kind") == kind_filter]
    all_benchmarks = _available_benchmarks(rows)

    benchmarks = selected_benchmarks if selected_benchmarks else all_benchmarks
    pivot = _pivot(rows, benchmarks)

    metric_key = order_metric
    pivot.sort(key=lambda r: (r.get(metric_key) is None, -(r.get(metric_key) or 0.0)))

    display_cols = ["Rank", "Model"] + [_display_benchmark(b) for b in benchmarks] + ["Overall"]
    rows_out = []
    for idx, r in enumerate(pivot, start=1):
        model_name = r.get("model", "")
        model_short_name = r.get("model_short_name")
        model_url = r.get("model_url")
        display_name = model_short_name or model_name
        if model_url:
            model_cell = f"[{display_name}]({model_url})"
        else:
            model_cell = display_name
        row = [idx, model_cell]
        row.extend([r.get(b) for b in benchmarks])
        row.append(r.get("overall"))
        rows_out.append(row)

    df = pd.DataFrame(rows_out, columns=display_cols)
    numeric_cols = [c for c in df.columns if c not in ("Rank", "Model")]
    return df, numeric_cols


def _init_choices() -> List[str]:
    rows = _collect_results(RESULTS_DIR)
    return _available_benchmarks(rows)


def _ranking_entries(bmks, metric, kind, query="", complete_only=True, approach="all"):
    rows = _collect_results(RESULTS_DIR)
    if kind != "all":
        rows = [r for r in rows if r.get("model_kind") == kind]
    if approach != "all":
        rows = [r for r in rows if r.get("model_approach") == approach]
    # An empty selection is explicit: never silently restore every dataset.
    if not bmks:
        return []
    pivot = _pivot(rows, bmks)
    for r in pivot:
        r["coverage"] = sum(isinstance(r.get(b), (int, float)) for b in bmks)
    pivot = [r for r in pivot if r["coverage"] and
             (not complete_only or r["coverage"] == len(bmks)) and
             query.casefold() in (r["model"] + " " + (r.get("model_short_name") or "")).casefold()]
    key = metric if metric in bmks else "overall"
    pivot.sort(key=lambda r: (r["coverage"] != len(bmks), r.get(key) is None, -(r.get(key) or 0)))
    return pivot


def _ranking_view(bmks, metric, kind, query="", complete_only=True):
    if not bmks:
        return '<p role="status">Select at least one dataset to view the ranking.</p>'
    pivot = _ranking_entries(bmks, metric, kind, query, complete_only)
    esc = lambda value: html.escape(str(value), quote=True)
    headers = ["Rank", "Model", "Mean", "Coverage"] + [_display_benchmark(b) for b in bmks]
    out = ['<div id="ranking_table"><table><caption>' + str(len(pivot)) +
           ' models · NDCG@10 · higher is better</caption><thead><tr>']
    out.extend('<th scope="col">' + esc(c) + '</th>' for c in headers)
    out.append('</tr></thead><tbody>')
    rank = 0
    for r in pivot:
        complete = r["coverage"] == len(bmks)
        if complete:
            rank += 1
        name = esc(r.get("model_short_name") or r["model"].rsplit("/", 1)[-1])
        url = r.get("model_url") or ""
        if url.startswith(("https://", "http://")):
            name = f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{name} ↗</a>'
        name += '<span class="model-tags">' + ''.join(
            f'<span class="model-tag tag-{esc(tag.lower())}">{esc(tag)}</span>'
            for tag in r.get("model_tags", [])
        ) + '</span>'
        name += '<span class="model-id">'  + esc(r["model"]) + '</span>'
        mean = f'{r["overall"]:.4f}' if complete else '—'
        out.append(f'<tr><td>{rank if complete else "—"}</td><td>{name}</td>'
                   f'<td class="score">{mean}</td><td class="partial">{r["coverage"]}/{len(bmks)}</td>')
        for b in bmks:
            value = r.get(b)
            out.append('<td>' + (f'{value:.4f}' if isinstance(value, (int, float)) else '—') + '</td>')
        out.append('</tr>')
    if not pivot:
        out.append(f'<tr><td colspan="{len(headers)}">No models match these filters.</td></tr>')
    out.append('</tbody></table></div>')
    return ''.join(out)


def _interactive_ranking(bmks, metric, kind, query="", complete_only=True, approach="all"):
    from pathlib import Path
    entries = _ranking_entries(bmks, metric, kind, query, complete_only, approach)
    rows = []
    rank = 0
    for r in entries:
        complete = r["coverage"] == len(bmks)
        if complete:
            rank += 1
        url = r.get("model_url") or ""
        rows.append(dict(rank=rank if complete else None,
                         name=r.get("model_short_name") or r["model"].rsplit("/",1)[-1],
                         id=r["model"], tags=r.get("model_tags", []),
                         url=url if url.startswith(("https://","http://")) else "",
                         mean=r["overall"] if complete else None,
                         coverage=f'{r["coverage"]}/{len(bmks)}',
                         scores=[r.get(b) for b in bmks]))
    payload = dict(headers=["Rank","Model","Mean","Coverage"]+[_display_benchmark(b) for b in bmks],
                   rows=rows, total=len({r["model_id"] for r in _collect_results(RESULTS_DIR)}), empty="Select at least one dataset." if not bmks else "No models match these filters.")
    template = Path(__file__).with_name("assets").joinpath("leaderboard-table.html").read_text()
    document = template.replace("__JUA_DATA__", json.dumps(payload).replace("<", "\\u003c"))
    return gr.HTML('<iframe title="Interactive JUÁ leaderboard" sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox allow-downloads allow-same-origin" allow="fullscreen" '
                   'style="width:100%;height:760px;border:0;border-radius:12px" srcdoc="'+html.escape(document,quote=True)+'"></iframe>')


def _benchmark_links_md(selected_benchmarks: List[str]) -> str:
    url_map = _benchmark_url_map()
    links = []
    for name in selected_benchmarks:
        label = _display_benchmark(name)
        url = url_map.get(name)
        if url:
            links.append(f"[{label}]({url})")
        else:
            links.append(label)
    if not links:
        return ""
    return "**Benchmarks:** " + " | ".join(links)


CHART_COLORS = ["#5794db", "#e08b53", "#65af8d", "#d2b257", "#bd6b9a", "#9c8cda", "#60b7bf", "#a5b36c"]


def _plot_style(fig, title, height=480):
    fig.update_layout(title=dict(text=title, font=dict(size=17)), template="plotly_dark", height=height,
                      paper_bgcolor="#191c22", plot_bgcolor="#191c22",
                      font=dict(family="Inter, system-ui, sans-serif", color="#d5d9e1", size=12),
                      colorway=CHART_COLORS,
                      margin=dict(l=60, r=135, t=80, b=130),
                      legend=dict(orientation="h", y=-.09, x=0, font=dict(size=11)),
                      hoverlabel=dict(bgcolor="#252b35", font_size=12),
                      hovermode="closest", uirevision=title)
    fig.update_xaxes(showline=False, zeroline=False, showgrid=False)
    fig.update_yaxes(showline=False, zeroline=False, gridcolor="rgba(210,220,235,.10)")
    return fig


def _label_curve_end(fig, x, y, label, color, row):
    valid = [(a,b) for a,b in zip(x,y) if b is not None]
    if valid:
        # A separate text trace follows legend visibility for the matching series.
        last_x, last_y = valid[-1]
        fig.add_trace(go.Scatter(x=[last_x], y=[last_y], text=[label], mode="text",
                                textposition="middle right", textfont=dict(color=color,size=10),
                                cliponaxis=False, hoverinfo="skip", showlegend=False,
                                legendgroup=label), row=row,col=1)


# Nominal parameter scales used by Jua-paper/scripts/plot_harrier_scaling.py.
# Keep explicit identifiers: digits in arbitrary model names are not parameter counts.
def _scaling_families(results_dir=None):
    """Discover evaluated families and parameter counts from model metadata."""
    families = {}
    results_dir = results_dir or RESULTS_DIR
    for model in _safe_listdir(results_dir):
        path = os.path.join(results_dir, model, "model_meta.json")
        if not os.path.isfile(path):
            continue
        payload = _load_json(path)
        meta = payload.get("meta", {})
        family = meta.get("extra", {}).get("family")
        size = meta.get("n_parameters")
        if family and isinstance(size, (int, float)) and not isinstance(size, bool) and np.isfinite(size) and size > 0:
            families.setdefault(family, []).append((size / 1_000_000, model))
    return {family: sorted(members) for family, members in sorted(families.items())}


def _scaling_plot(benchmarks, metric):
    rows = _collect_results(RESULTS_DIR, metric)
    scores = {(r["model_id"], r["benchmark"]): r["ndcg@10"] for r in rows}
    benchmarks = benchmarks or []
    families = _scaling_families()
    panel_count = len(families) + 1
    fig = make_subplots(rows=panel_count, cols=1,
                        subplot_titles=["Mean across selected datasets"] + [f"{f} · by dataset" for f in families],
                        vertical_spacing=min(.10, .35 / panel_count))
    colors = CHART_COLORS
    for family_index, (family, members) in enumerate(families.items()):
        sizes = [size for size, _ in members]
        means = []
        for _,model in members:
            values = [scores.get((model,b)) for b in benchmarks]
            means.append(sum(values)/len(values) if values and all(v is not None for v in values) else None)
        hover = "%{text}<br>Parameters: %{x:,.0f}M<br>" + metric.upper() + ": %{y:.4f}<extra></extra>"
        fig.add_trace(go.Scatter(x=sizes,y=means,mode="lines+markers",name=family,legendgroup=family,
                                marker=dict(size=8,line=dict(width=2,color="#191c22")),
                                text=[m for _,m in members], connectgaps=False,
                                line=dict(color=colors[family_index % len(colors)],width=2,dash="solid" if family_index==0 else "dash"),hovertemplate=hover),row=1,col=1)
        _label_curve_end(fig,sizes,means,family,colors[family_index % len(colors)],1)
        for i,b in enumerate(benchmarks):
            fig.add_trace(go.Scatter(x=sizes,y=[scores.get((m,b)) for _,m in members],
                                    mode="lines+markers", name=_display_benchmark(b),legendgroup=_display_benchmark(b),
                                    marker=dict(size=8,line=dict(width=2,color="#191c22")),
                                    showlegend=family_index==0,connectgaps=False,
                                    text=[m for _,m in members],
                                    line=dict(color=colors[i%len(colors)],width=2),hovertemplate=hover),row=family_index+2,col=1)
            _label_curve_end(fig,sizes,[scores.get((m,b)) for _,m in members],_display_benchmark(b),colors[i%len(colors)],family_index+2)
    ticks = sorted({size for members in families.values() for size, _ in members})
    fig.update_xaxes(type="log", title="Parameters (millions, log scale)",
                     tickvals=ticks, ticktext=[f"{v/1000:g}B" if v >= 1000 else f"{v:g}M" for v in ticks],
                     tickangle=-45)
    fig.update_yaxes(range=[0,1],title=metric.upper())
    if not benchmarks:
        fig.add_annotation(text="Select at least one dataset",x=.5,y=1.06,xref="paper",yref="paper",showarrow=False)
    # Separate nearby endpoint labels without changing the plotted scores.
    for axis in ["y"] + [f"y{i}" for i in range(2, panel_count + 1)]:
        labels = sorted([t for t in fig.data if t.mode == "text" and t.yaxis == axis], key=lambda t:t.y[0])
        previous = -.05
        for trace in labels:
            position = max(trace.y[0], previous + .045)
            trace.y = [position]
            previous = position
    return _plot_style(fig,"Model size vs. quality",max(600, panel_count * 360))


def _scaling_values(benchmarks, metric):
    rows = _collect_results(RESULTS_DIR, metric)
    scores = {(r["model_id"],r["benchmark"]):r["ndcg@10"] for r in rows}
    benchmarks = benchmarks or []
    records = []
    for family,members in _scaling_families().items():
        for size,model in members:
            values = [scores.get((model,b)) for b in benchmarks]
            mean = sum(values)/len(values) if values and all(v is not None for v in values) else None
            records.append([family, model, f"{size/1000:g}B" if size>=1000 else f"{size:g}M",mean]+values)
    df = pd.DataFrame(records,columns=["Family","Model","Parameters","Mean"]+[_display_benchmark(b) for b in benchmarks])
    numeric = df.columns[3:]
    styled = df.style.format({c:"{:.4f}" for c in numeric},na_rep="—")
    available = [c for c in numeric if df[c].notna().any()]
    if available:
        styled = styled.background_gradient(cmap="Greens",subset=available,axis=0)
    return gr.Dataframe(styled,interactive=False,label=metric.upper()+" · exact values",wrap=True)


def _scaling_panel(benchmarks,metric):
    return _scaling_plot(benchmarks,metric), _scaling_values(benchmarks,metric)


def _compare_panel(models, benchmarks, metric, render_values=True):
    """Radar axes share the original 0–1 score scale; never interpolate missing runs."""
    models = list(dict.fromkeys(models or []))[:4]
    benchmarks = list(dict.fromkeys(benchmarks or []))
    rows = _collect_results(RESULTS_DIR, metric)
    scores = {(r["model_id"], r["benchmark"]): r["ndcg@10"] for r in rows}
    metadata = {r["model_id"]: r for r in rows}
    columns = ["Model", "Stage", "Approach", "Coverage"] + [_display_benchmark(b) for b in benchmarks] + ["Mean"]
    fig = go.Figure()
    records, omitted = [], []
    if len(benchmarks) < 3 or not models:
        message = "Select at least three datasets and one model to draw a radar."
    else:
        names = [_display_benchmark(b) for b in benchmarks]
        for model in models:
            meta = metadata.get(model)
            label = (meta.get("model_short_name") or meta["model"]) if meta else model
            values = [scores.get((model,b)) for b in benchmarks]
            if not meta or any(v is None or not np.isfinite(v) for v in values):
                omitted.append(label)
                continue
            color = CHART_COLORS[models.index(model)]
            fig.add_trace(go.Scatterpolar(
                r=values+[values[0]], theta=names+[names[0]],
                mode="lines+markers", name=html.escape(label),
                line=dict(color=color, width=2, dash=["solid","dash","dot","dashdot"][models.index(model)]),
                marker=dict(size=6,color=color), fill="toself", opacity=.85,
                connectgaps=False,
                hovertemplate=html.escape(label)+"<br>%{theta}<br>"+metric.upper()+": %{r:.4f}<extra></extra>",
            ))
            # A low-opacity fill keeps overlapping profiles readable.
            rgb = tuple(int(color[i:i+2],16) for i in (1,3,5))
            fig.data[-1].fillcolor = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.06)"
            tags = meta["model_tags"]
            records.append([label,tags[0],tags[1],f"{len(values)}/{len(benchmarks)}"] +
                           [round(v,4) for v in values]+[round(sum(values)/len(values),4)])
        message = f"**{len(records)} models compared** · {len(benchmarks)} datasets · {metric.upper()} · fixed 0–1 scale."
        if omitted:
            message += "\n\nExcluded because evaluations are incomplete for this metric: " + ", ".join("`"+label.replace("`", "")+"`" for label in omitted) + "."
        if any(metadata.get(m,{}).get("model_kind")=="reranker" for m in models) and any(metadata.get(m,{}).get("model_kind")=="retrieval" for m in models):
            message += "\n\nSelection includes retrieval and reranking: candidate generation and run settings differ."
    if not records:
        fig.add_annotation(text="Select models with complete evaluations on at least three datasets",xref="paper",yref="paper",x=.5,y=.5,showarrow=False)
    _plot_style(fig,"Performance profile · "+metric.upper(),570)
    fig.update_layout(margin=dict(l=90,r=90,t=70,b=110),
                      polar=dict(bgcolor="#191c22",
                                 radialaxis=dict(range=[0,1],tickvals=[.25,.5,.75,1],tickformat=".2f",gridcolor="rgba(210,220,235,.14)",linecolor="rgba(210,220,235,.14)"),
                                 angularaxis=dict(gridcolor="rgba(210,220,235,.14)",linecolor="rgba(210,220,235,.14)")),
                      legend=dict(orientation="h",y=-.18,x=0))
    return fig, gr.Dataframe(pd.DataFrame(records,columns=columns), interactive=False,
                            label="Exact scores · mean across selected datasets",wrap=False, render=render_values,
                            column_widths=[260,110,120,90]+[125]*(len(benchmarks)+1),
                            show_fullscreen_button=True,
                            datatype=["str"]*4+["number"]*(len(benchmarks)+1)), message


def main():
    with gr.Blocks(title="JUÁ Leaderboard", theme=gr.themes.Default(primary_hue="green", neutral_hue="slate"), css=TABLE_CSS) as demo:
        choices = _init_choices()
        rows = _collect_results(RESULTS_DIR)
        gr.HTML("""<header id="hero"><div class="eyebrow">BRAZILIAN LEGAL INFORMATION RETRIEVAL</div>
        <h1>JUÁ Leaderboard</h1><p>Find the right model for Brazilian legal search.
        Compare retrieval and reranking performance across Portuguese legal and regulatory collections.</p>
        <nav aria-label="Project links"><a href="https://doi.org/10.1007/s10579-026-09977-x">Read the paper ↗</a>
        <a href="https://github.com/ufca-llms/jua">GitHub ↗</a>
        <a href="https://github.com/ufca-llms/jua/blob/main/docs/leaderboard.md">Submit a result ↗</a></nav></header>""")
        gr.HTML(f'<div id="summary"><span><strong>{len({r["model_id"] for r in rows})}</strong>total model configurations</span>'
                f'<span><strong>{len(choices)}</strong>datasets</span><span><strong>NDCG@10</strong>evaluation metric</span></div>')
        with gr.Tabs():
            with gr.Tab("Leaderboard"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=360):
                        gr.Markdown("**NDCG@10** · Higher is better. Mean scores give every selected dataset equal weight.")
                        table = _interactive_ranking(choices, "overall", "all")
                    with gr.Column(scale=1, min_width=260, elem_id="ranking_filters"):
                        gr.Markdown("### Refine results")
                        query = gr.Textbox(label="Search models", placeholder="Model or organization…")
                        kind_filter = gr.Dropdown(choices=[("Retrieval", "retrieval"), ("Reranking", "reranker"), ("All types", "all")],
                                                  value="all", label="Pipeline stage")
                        approach_filter = gr.Dropdown(choices=[("All approaches", "all"), ("Decision", "decision"), ("Lexical", "lexical"), ("Embeddings", "dense"), ("Sparse", "sparse"), ("Baseline", "baseline")], value="all", label="Model approach")
                        order_metric = gr.Dropdown(choices=[("Mean NDCG@10", "overall")] + [(_display_benchmark(b), b) for b in choices],
                                                   value="overall", label="Sort by")
                        benchmark = gr.CheckboxGroup(choices=[(_display_benchmark(b), b) for b in choices], value=choices, label="Datasets in the score")
                        complete = gr.Checkbox(value=True, label="Only complete evaluations")
                        gr.Markdown("Incomplete evaluations have no rank or mean. Compare retrieval and reranking within their respective pipelines.")
                inputs = [benchmark, order_metric, kind_filter, query, complete, approach_filter]
                for control in inputs:
                    control.change(_interactive_ranking, inputs=inputs, outputs=table)
            with gr.Tab("Compare models"):
                gr.Markdown("## Compare model profiles\nEach axis is a dataset, with the same 0–1 score scale. Select up to four models. Hover for exact values and click a legend entry to hide a profile. Polygon area does not determine the ranking.")
                compare_choices = list({r["model_id"]: r.get("model_short_name") or r["model"] for r in rows}.items())
                preferred = ["bm25-anserini", "sbert_Qwen_Qwen3-Embedding-4B", "sbert_ufca-llms_jua-4B-mixed", "rerank_martelo_Martelo-1-g4_pt_3l"]
                defaults = [m for m in preferred if m in dict(compare_choices)]
                first_plot, first_values, first_status = _compare_panel(defaults, choices, "ndcg@10", render_values=False)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4,min_width=360):
                        radar = gr.Plot(first_plot, label="Model performance radar")
                        compare_status = gr.Markdown(first_status)
                    with gr.Column(scale=1,min_width=260):
                        compare_models = gr.Dropdown(choices=[(label,mid) for mid,label in compare_choices],value=defaults,multiselect=True,max_choices=4,label="Models (up to 4)")
                        compare_metric = gr.Dropdown(choices=[("NDCG@10","ndcg@10"),("MRR@10","mrr@10"),("MAP@10","map@10"),("Recall@10","recall@10"),("Precision@10","p@10")],value="ndcg@10",label="Metric")
                        compare_datasets = gr.CheckboxGroup(choices=[(_display_benchmark(b),b) for b in choices],value=choices,label="Datasets (at least 3)")
                        gr.Markdown("Only models with scores on every selected dataset are drawn. Missing results are never treated as zero.")
                compare_values = first_values.render()
                for control in (compare_models,compare_datasets,compare_metric):
                    control.change(_compare_panel,inputs=[compare_models,compare_datasets,compare_metric],outputs=[radar,compare_values,compare_status])
            with gr.Tab("Size vs. quality"):
                core = [b for b in choices if b in {"JuaRetrieval", "JurisTCURetrieval", "NormasTCURetrieval", "UlyssesRFCorpusRetrieval", "BRTaxQARetrieval"}]
                gr.Markdown("## How much does model size help?\nCompare evaluated model families: Harrier and Qwen embeddings, and D3, Saracura and Decider decision rerankers. Family membership is recorded in model metadata; Saracura versions use different backbone architectures. The horizontal axis is logarithmic; the vertical axis shows evaluation quality, not speed or memory use.")
                with gr.Row():
                    size_metric = gr.Dropdown(choices=[("NDCG@10", "ndcg@10"), ("MRR@10", "mrr@10"), ("MAP@10", "map@10"), ("Recall@10", "recall@10"), ("Precision@10", "p@10")], value="ndcg@10", label="Metric")
                    size_datasets = gr.CheckboxGroup(choices=[(_display_benchmark(b), b) for b in choices], value=core, label="Datasets")
                gr.Markdown("The mean includes a model only when it has scores on every selected dataset. Missing evaluations create gaps. Lines connect evaluated model sizes and do not estimate intermediate sizes. BM25 and models without a recorded family and parameter count are excluded. D3 counts include vision encoders; other families may use nominal scales. Retrieval and BM25 top-100 reranking are different pipelines: compare within families, and consult model metadata for count sources.")
                scaling = gr.Plot(_scaling_plot(core, "ndcg@10"), label="Model scaling")
                scaling_values = _scaling_values(core, "ndcg@10")
                for control in (size_metric, size_datasets):
                    control.change(_scaling_panel, inputs=[size_datasets, size_metric], outputs=[scaling,scaling_values])
            with gr.Tab("Datasets"):
                gr.Markdown("## The collections\nExplore the datasets represented in the submitted evaluations.")
                urls = _benchmark_url_map()
                for b in choices:
                    title = _display_benchmark(b)
                    link = urls.get(b)
                    gr.Markdown(f"### {title}\nTask: `{b}`" + (f" · [Dataset on Hugging Face]({link})" if link else ""))
            with gr.Tab("Methodology"):
                gr.Markdown("""## How to read the leaderboard
**NDCG@10** measures the quality of the first ten search results, accounting for relevance and position. Scores are displayed on their original 0–1 scale; higher is better.

**Mean** gives each selected dataset equal weight. Changing the dataset selection changes both the mean and ranking. Missing evaluations are never treated as zero. Only configurations with results on every selected dataset receive a rank and mean.

**Retrieval** searches a corpus; **reranking** reorders a candidate set produced by a retrieval stage. Candidate generation and run settings matter: consult each model's linked documentation before drawing conclusions across pipelines.

Small score differences do not establish statistical significance. This page does not estimate confidence intervals.

### Contribute an evaluation
Run a registered model on the benchmark collections and submit metrics and model metadata through a pull request.
[Evaluation and submission guide](https://github.com/ufca-llms/jua/blob/main/docs/leaderboard.md) · [Add a model](https://github.com/ufca-llms/jua/blob/main/docs/models.md) · [Add a dataset](https://github.com/ufca-llms/jua/blob/main/docs/datasets.md)
""")

        gr.Markdown("---")
        with gr.Accordion("Cite JUÁ", open=False):
            gr.Markdown(
                "If you use JUÁ, please cite "
                "[JUÁ -- A Benchmark for Information Retrieval in Brazilian Legal Text Collections](https://doi.org/10.1007/s10579-026-09977-x):\n\n"
                "```bibtex\n"
                "@article{Pereira2026,\n"
                "  author  = {Pereira, Jayr and\n"
                "             Fernandes, Leandro Carísio and\n"
                "             de Brito, Erick and\n"
                "             Lotufo, Roberto and\n"
                "             Bonifacio, Luiz},\n"
                "  title   = {{JUÁ}---A Benchmark for Information Retrieval\n"
                "             in Brazilian Legal Text Collections},\n"
                "  journal = {Language Resources and Evaluation},\n"
                "  year    = {2026},\n"
                "  month   = dec,\n"
                "  volume  = {61},\n"
                "  number  = {1},\n"
                "  pages   = {9},\n"
                "  issn    = {1574-0218},\n"
                "  doi     = {10.1007/s10579-026-09977-x},\n"
                "  url     = {https://doi.org/10.1007/s10579-026-09977-x}\n"
                "}\n"
                "```"
            )

        gr.Markdown("---")

        logo_html = []
        brasao_uri = _img_to_data_uri(UFCA_BRASAO)
        llms_uri = _img_to_data_uri(UFCA_LLMS_LOGO)
        if brasao_uri:
            logo_html.append(
                f'<a href="https://ufca.edu.br" target="_blank">'
                f'<img src="{brasao_uri}" style="width:100px;height:auto;"/></a>'
            )
        if llms_uri:
            logo_html.append(
                f'<a href="https://ufca-llms.github.io" target="_blank">'
                f'<img src="{llms_uri}" style="width:100px;height:auto;"/></a>'
            )
        if logo_html:
            gr.HTML(
                '<div style="display:flex;gap:24px;align-items:center;justify-content:center;">'
                + "".join(logo_html)
                + "</div>"
            )

    demo.launch()


if __name__ == "__main__":
    main()
