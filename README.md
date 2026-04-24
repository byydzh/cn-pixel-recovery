# Chinese Pixelated Text Recovery

Semantic proposal and visual re-rendering verification for recovering pixelated
Chinese text in chat screenshots. The system is built around a four-module
closed loop: detect the pixelated region, propose character candidates using a
language model and a vision-language model, verify each candidate by
re-rendering and pixel-level comparison, and rank by a Bayesian log-posterior
joint score.

EE5811 Project — 2026 Spring, CityU HK

## The short version

- **Project intuition.** Chinese has ≈ 4000 common characters. Pure visual
  template matching doesn't scale; pure language-model guessing is too
  unconstrained on short spans. But when the visible context is structurally
  informative (e.g. `辽宁省沈阳市□□□□□` — province and city already
  narrow the downtown / road continuation), a language model can propose a
  small set of plausible candidates and a visual verifier can reject the wrong
  ones by comparing re-rendered pixels to the observed mosaic.
- **Result — controlled setting.** When the verifier's rendering pipeline
  matches the image it is verifying against (synthetic benchmark), the system
  reaches **100 % Exact-Match** at easy difficulty and 75 – 87 % at medium
  difficulty.
- **Result — real WeChat screenshots.** Under cross-engine rendering (gallery
  rendered by PIL, test images rendered by Chromium ClearType), the full
  pipeline reaches 29.5 % Exact-Match, only +0.9 pp above a naive VLM-OCR
  baseline at 28.6 % on the same 210 samples — a gap within the day-to-day
  VLM snapshot drift we measured. The qualitative *per-span-type pattern*
  matches the project's hypothesis (address +4.3 pp, name +4.3 pp, phone
  −5.7 pp vs naive VLM OCR): the pipeline helps where hierarchical or weak
  semantic priors are usable and regresses where no semantic prior exists.
  See [notebooks/00_final_demo.ipynb](notebooks/00_final_demo.ipynb) §7 and
  §12 for the diagnosis.

## Read first

**[`notebooks/00_final_demo.ipynb`](notebooks/00_final_demo.ipynb)** is the
main deliverable. It walks through:

- the problem and hypothesis (§1)
- the four-module architecture (§3)
- the key design choices accumulated during the project (§4)
- evaluation on synthetic data (§6) and real WeChat screenshots (§7 – §8)
- a single-sample walkthrough of the internal pipeline state (§9)
- four case studies with images (§10)
- honest limitations and future-work directions (§11 – §13)

The notebook is self-contained and can be re-executed against the committed
data.

## Repository layout

```
├── notebooks/00_final_demo.ipynb    Main report (read this)
├── src/cn_pixel/                    Production Python package
│   ├── decode/                      Span decoder, visual lattice, Viterbi, bigram LM
│   ├── detect/                      Mosaic detector, render-parameter estimator
│   ├── lm/                          LLM proposer, semantic analyzer, call-cache
│   ├── verify/                      Fingerprint DB, per-block match, stroke features
│   └── data/                        Renderer + pixelation helpers
├── scripts/
│   ├── eval_wechat_pipeline.py      Full closed-loop evaluation entry point
│   ├── eval_synthetic_pipeline.py   Same pipeline wired for synthetic datasets
│   ├── phase11_eval_render_match.py Optional multi-config render-match wrapper
│   └── baseline_vlm_only.py         Naive VLM-OCR baseline (no pipeline)
├── tests/                           20 unit tests for decoder / verifier / scorer
├── data/
│   ├── wechat_screenshots/          210 samples (clear + pixelated + metadata)
│   ├── synthetic/blocksize_4/       200 samples for the synthetic benchmark
│   └── cache/                       Small lexical priors + bigram LM JSON
└── results/                         Evaluation outputs loaded by the notebook
```

## Install

Dependencies are managed with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

Core packages: `numpy`, `pillow`, `openai`, `httpx`. Notebook/plotting extras
(`matplotlib`, `ipykernel`, `pandas`) are in the `[notebook]` optional group.

## Run the notebook

```bash
uv run jupyter notebook notebooks/00_final_demo.ipynb
```

All evaluation results the notebook loads are committed under
[`results/`](results/), so the notebook executes without making any network
calls.

## Reproduce the evaluations (optional)

The evaluation scripts talk to a vision-capable chat model over an
OpenAI-compatible `/chat/completions` endpoint. We used Google's
Gemini-3-flash (served via the Poe API, which exposes that interface), but
any endpoint that returns image-aware completions should work — the scripts
only depend on the standard OpenAI request/response shape.

Put your API key in a `.env` file at the project root:

```
POE_API: <your-api-key>
```

If your network needs a proxy to reach the API endpoint, add
`HTTP_PROXY: <your-proxy-url>` to the same file. Otherwise omit the line.

Then:

```bash
# Full closed-loop pipeline on 210 WeChat samples
uv run python scripts/eval_wechat_pipeline.py \
    --mode oracle --concurrency 4 \
    --llm-cache-mode record \
    --llm-cache-path results/phase7_wechat/cache/your_run.jsonl \
    --output results/phase7_wechat/your_run.json

# Naive VLM-only baseline on the same 210 samples
uv run python scripts/baseline_vlm_only.py --concurrency 4

# Synthetic benchmark (blocksize_4 set, 200 samples)
uv run python scripts/eval_synthetic_pipeline.py --concurrency 4
```

First run builds a fingerprint-DB cache under
`data/cache/char_fingerprint/` (~ 280 MB, excluded from git; rebuilt lazily
on demand).

## Tests

```bash
uv run pytest tests/
```

20 unit tests cover the span decoder, lattice prior application, per-block
matching, log-posterior scoring, Viterbi assembly, stroke-channel wiring, and
VLM-gate behaviour.

## License

Course project — not intended for production use.
