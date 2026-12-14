# Leaderboard Outputs

## Where results are stored
- **Metrics**: `leaderboard/<model>/<Benchmark>.json`
- **Raw results**: `results/leaderboard/<model>/<Benchmark>_results.json`
- **Model metadata**: `leaderboard/<model>/model_meta.json`

## Metrics file format
```json
{
  "model": "bm25/anserini",
  "task": "JuaRetrieval",
  "metrics": {
    "ndcg": {"NDCG@10": 0.1234},
    "map": {"MAP@10": 0.0567},
    "recall": {"Recall@10": 0.3456},
    "precision": {"P@10": 0.1111},
    "mrr": {"MRR@10": 0.0789}
  },
  "overall_score": 0.1234
}
```

## Update the leaderboard
Run the model on the desired benchmark:
```
python -m jua.cli run --model <id> --benchmark <dataset-id>
```

This command updates the leaderboard files under `leaderboard/`. Raw retrieval outputs should stay under `results/`.

## Submitting a new run
Leaderboard updates should be submitted through a pull request.

### What should be included in the PR
- The metrics files under `leaderboard/<model>/JuaRetrieval.json`
- `leaderboard/<model>/model_meta.json`
- Any registry changes required to identify the model or benchmark:
  - `jua/models/registry.json`
  - `jua/benchmarks/registry.json`

### What should not be included in the PR
- Raw run files such as `*_results.json`
- Large embedding artifacts
- Temporary notebooks or local experiment files

Raw outputs belong in `results/` for local inspection, but they should generally not be committed as part of a leaderboard submission.

## Recommended PR checklist
Before opening the PR, make sure that:
- The model has a stable identifier in `jua/models/registry.json`
- The benchmark is already registered, or the PR includes the benchmark registration
- `leaderboard/<model>/model_meta.json` contains at least:
  - model name
  - provider
  - description
  - URL when available
  - `model_type`
- Each metrics file follows the expected JSON structure
- The reported benchmark names match the registered task names exactly
- The leaderboard app can read the new files without errors

## Recommended PR description
The PR description should make it easy to audit the submission. At minimum, include:
- Model identifier
- Model source (for example, Hugging Face model page or local checkpoint lineage)
- Benchmarks evaluated
- Whether the submission is retrieval or reranking
- Any non-default evaluation settings used in the run
- A short note on how the run was produced

Example:

```md
## Summary
- Model: `qwen3-embedding-4b-jua-jurisprudencia`
- Type: retrieval
- Benchmarks: `jua`, `juris-tcu`, `normas-tcu`

## Provenance
- Source: https://huggingface.co/ufca-llms/Qwen3-Embedding-4B-jua-jurisprudencia
- Evaluation command: `python -m jua.cli run --model qwen3-embedding-4b-jua-jurisprudencia --all_datasets`

## Notes
- This PR adds leaderboard metrics and model metadata only.
```

## Review expectations
A leaderboard PR should be reviewable from the repository contents alone. Reviewers should be able to answer:
- What model was evaluated?
- On which benchmarks?
- Is the model metadata consistent with the leaderboard entry?
- Are the files placed in the correct directories?
- Does the submission avoid committing raw artifacts that should remain outside the repository?

## Gradio app
The app reads `leaderboard/` by default. To run:
```
python3 leaderboard_app.py
```

### Exploring the leaderboard

The Leaderboard tab supports model search, retrieval/reranking filters, dataset selection,
and sorting by mean NDCG@10 or an individual dataset. All types is selected by default.
The mean gives each selected dataset equal weight. Only configurations evaluated on
all selected datasets receive a rank and mean; disable the completeness filter to
inspect partial evaluations without including them in the ranking. No dataset selection
shows an empty state. Download CSV exports the current filtered and sorted rows.

The Datasets tab links to the evaluated collections. The Methodology tab explains
scores, coverage, and the differences between retrieval and reranking pipelines.

### Size vs. quality

The Size vs. quality tab follows the paper's Harrier (270M, 0.6B, 27B) and
Qwen (0.6B, 4B, 8B) first-stage scaling comparison. These are nominal parameter
scales, not memory or latency measurements. Select a metric and datasets to view
the complete-coverage mean and per-dataset curves for each family. Missing scores
remain gaps. Models outside these reference families are not included.

All charts use Plotly for hover values, zoom/pan, legend toggles, and PNG export
from the chart toolbar. Scaling panels are stacked for readability in narrow views.

### Custom ranking table

The ranking uses `assets/leaderboard-table.html`, embedded in the Gradio app.
Rank and model columns stay fixed during horizontal scrolling. Click a heading
to toggle numeric or alphabetical ordering; missing values remain last. Search
within the table matches model names, identifiers, and type tags. The CSV button
exports the visible rows in their current order, and Expand opens the table in
full screen. Sidebar changes rebuild the table and reset its local search/order.
No changes to run submissions or model metadata are required.

### Model filters and table colors

Pipeline stage (Retrieval/Reranking) and approach (Decision, Lexical/sparse,
Embeddings/dense, Sparse, Baseline) are independent filters. Both default to all.
JEV and Martelo decision adapters are recognized separately from dense reranking.
Optional `meta.approach` values (`decision`, `lexical`, `dense`, `sparse`, `baseline`)
can explicitly classify additional models; existing submissions remain compatible.

Score colors use an independent min–max scale for each column, excluding missing
scores. Sidebar filters recompute the domains; local table search and sorting keep
them stable. Equal values use a neutral midpoint. Colors show relative performance
within a column, not absolute comparability across columns.

The table Contrast slider applies a power curve to each column's normalized colors
(default 8, adjustable from 1 to 8). The column maximum stays at full intensity;
higher contrast fades lower scores, making leaders easier to distinguish even
when a weak baseline stretches the range. Scores, rankings, and CSV are unchanged.

### Compare models

Compare up to four configurations using an interactive radar and exact-values
table. Each axis is a dataset on the same unnormalized 0–1 score scale. Choose
NDCG@10, MRR@10, MAP@10, Recall@10, or Precision@10 and at least three datasets.
Models missing any selected evaluation are excluded with an explicit notice;
missing values never become zero. The table shows stage, approach, coverage,
per-dataset scores, and the unweighted mean. Polygon area does not define ranking.
Retrieval and reranking selections retain a pipeline comparability notice.


### Families and size vs. quality

The size chart discovers families from each submission's `model_meta.json`:

```json
{
  "meta": {
    "n_parameters": 4540000000,
    "extra": {
      "family": "D3",
      "parameter_count_source": "https://huggingface.co/vllm-sr/d3-mini",
      "parameter_count_basis": "published model card total"
    }
  }
}
```

`n_parameters` is an absolute count, not millions. Entries with no family or
positive finite count are excluded. Members are ordered by parameter count;
new families get their own plot panel and exact-values rows automatically.
The mean requires scores on every selected dataset; missing scores remain gaps.

Imported D3 and Saracura results use only `reranked_by_top_k["100"]` from
`../decision-models-legal-reranking/assets/` files (one directory per
model). Each benchmark JSON records the original file and SHA-256. Baseline,
top-10 and top-50 metrics are excluded. These are externally evaluated decision
rerankers; this import does not add an inference adapter to the CLI.

D3 sizes are published total parameters, including the vision encoder:
[edge](https://huggingface.co/vllm-sr/d3-edge) 0.59B,
[nano](https://huggingface.co/vllm-sr/d3-nano) 2.21B,
[mini](https://huggingface.co/vllm-sr/d3-mini) 4.54B,
[flash](https://huggingface.co/vllm-sr/d3-flash) 8.39B, and
[turbo](https://huggingface.co/vllm-sr/d3-turbo) 26.09B.
[Saracura v0](https://huggingface.co/felhen-ai/saracura-ptbr-v0) is 322M;
[Saracura 4B](https://huggingface.co/felhen-ai/saracura-ptbr-4b) uses the nominal
4B backbone scale. Saracura is a product family with different backbone
architectures (mmBERT and Qwen3.5), not a controlled architecture-scaling study.
Harrier and Qwen retain their nominal scales. The chart compares parameter
counts, not active parameters, latency, memory or compute. Retrieval and
reranking use different pipelines; compare within families and consult each
submission's settings before interpreting cross-family differences.


Decider 1.2 results are also imported from the same source project's
`resultados_metricas.json`: the means are verified against per-query metrics
and mapped to the leaderboard schema at cutoffs 10 and 100. The corresponding
`runs/Decider Flash 1.2 (4B)/` and `runs/Decider 1.2 (27B)/` Parquet files are
checked for finite scores and duplicate query/document pairs; their hashes and
report keys are recorded in each result JSON. Family `Decider 1.2` uses the
nominal 4B and 27B sizes recorded in those source evaluation directories.
No unavailable cutoffs are synthesized. Both use BM25 top-100 and `g4_pt_3l`.
