# LLM-Enriched Semantic IDs for Cold-Start Generative Recommendation

Research scaffold for: **"Does LLM-enriched item text improve semantic-ID
generation for cold-start items over content-only semantic IDs?"**

> 📋 Research plan: [`PLAN.md`](PLAN.md) · Paper skeleton: [`PAPER_OUTLINE.md`](PAPER_OUTLINE.md)
> 🎓 **Explainer package for the supervisor: [`explain/`](explain/) — open `explain/README.md`
> or `explain/deck.html` (browser deck with diagrams and results)**

## The approach in one picture

```
                         ┌────────────────────────────────────┐
   items.csv ──► text ──►│ encoder (MiniLM) → RQ-VAE         │──► Semantic IDs
              (content-  │ quantizer → (c1, c2, c3) per item │    = discrete tokens
               only)     └────────────────────────────────────┘
                                        │
   items.csv ──► text ──►[LLM 7B] ──► text_enriched ──► same pipeline ──► Semantic IDs
                ("Title . Genres: ...")   (preference-      (our method)
                                           grounded desc)
                                        │
                              ┌─────────▼───────────┐
                              │ ARRecommender        │  next item = generate its
                              │ (causal transformer) │  3 code tokens, greedily
                              └─────────┬───────────┘
                                        ▼
                    full-ranking eval:  Recall@K / NDCG@K on cold + warm test sets
```

**Why this works for cold-start:** semantic IDs come from the item's *text*, not
from interactions. A brand-new item still gets a real ID, so the generator can
in principle produce it. LLM enrichment is what makes that ID *meaningful*.

## Quickstart (30-day plan, phases 1–2)

```bash
# 0. install (most already in your env)
pip install -r requirements.txt

# 1. tests: verify metrics + split logic before burning GPU time
python -m pytest tests/ -q

# 2. data
python scripts/prepare_data.py --dataset ml-1m --cold-frac 0.2

# 3a. baselines (ItemKNN is the "strong simple baseline" reviewers demand)
python scripts/train_baselines.py --model itemknn --dataset ml-1m
python scripts/train_baselines.py --model sasrec  --dataset ml-1m --epochs 30

# 3b. baseline semantic IDs (content-only text) — apples-to-apples control
python scripts/train_rqvae.py --dataset ml-1m --text-col text --quantizer kmeans

# 4. OUR METHOD: enrich item text with a local LLM (one offline pass)
python scripts/enrich_items.py --dataset ml-1m --limit 5   # smoke test first
python scripts/enrich_items.py --dataset ml-1m

# 5. semantic IDs from enriched text, then the generative recommender
python scripts/train_rqvae.py --dataset ml-1m --text-col text_enriched --quantizer kmeans
python scripts/train_tiger.py --dataset ml-1m --text-col text_enriched
python scripts/train_tiger.py --dataset ml-1m --text-col text   # control run

# 6. paper table (multi-seed aggregation if you ran >1 seed)
python scripts/make_tables.py --dataset ml-1m --ks 10 20 50
```

Every run writes a JSON with all args + metrics to `artifacts/results/`
or `artifacts/baselines/` — use these for the paper tables and for
multi-seed aggregation (`recsys.metrics.aggregate_across_seeds`).

## Verified end-to-end on ml-100k (2026-12-01)

```
itemknn   recall@10=0.058  ndcg@10=0.028     (k=50)
sasrec    recall@10=0.072  ndcg@10=0.034     (10 epochs)
semantic  residual ratio 0.41 (k-means, 3×256 codes, all 3 levels used)
tiger     recall@10=0.004  ndcg@10=0.002     (3 epochs — needs the real run)
```

Two findings that shaped the design (documented so you don't re-debug them):

1. **VQ-VAE codebook collapse.** The learned RQ-VAE collapsed to a single code
   per level (all items got the same ID). Fixed by making `RecursiveKMeansQuantizer`
   the default quantizer: for a *fixed* catalog the IDs can be computed once with
   residual k-means — deterministic, no collapse, trivially reproducible. The
   learned VQ path stays available as `--quantizer vqvae` (ablation only).
2. **Left-padding → NaN.** History sequences left-padded with 0 produced
   fully-masked attention rows → NaN logits → *fake rank-1* for the target and
   inflated Recall@K (0.23 vs the true 0.004). Fixed by right-padding during
   training and scoring length-bucketed (unpadded) histories, plus
   `nan_to_num(-1e30)` in the ranker as a backstop.
   **Lesson: always assert `np.isfinite(scores).all()` after any eval change.**

## Layout

```
plan roadmap .................. PLAN.md
paper outline ................. PAPER_OUTLINE.md
src/recsys/
  data/download.py ........... MovieLens loaders, id remapping, canonical schema
  data/splits.py ............. temporal leave-one-last + cold-start protocol
  data/dataset.py ............ training pairs + shared EvalCases
  models/itemknn.py .......... strong simple baseline
  models/sasrec.py ........... discriminative deep baseline
  models/rqvae.py ............ residual quantizer → semantic IDs
  models/tiger.py ............ autoregressive recommender over semantic IDs
                             (incl. exact full-ranking log-prob scorer)
  enrich.py .................. LLM item enrichment (cached, resumable)
  embed.py ................... sentence embeddings for RQ-VAE input
  evaluate.py ................ shared full-ranking evaluation (no metrics drift)
  metrics.py .................. Recall@K / NDCG@K + multi-seed aggregation
tests/ ........................ metrics + split correctness (run before experiments)
scripts/ ...................... the CLI pipeline above
```

## Design rules (protect these)

1. **One evaluation path.** `evaluate.py` is the only place ranks are computed —
   every model is scored through it, so numbers across models are comparable.
2. **Temporal splits only.** Never train on a user's future interactions.
3. **Cold items are purged** from train/valid, never from test.
4. **≥3 seeds** for any headline number, reported as mean ± std.
5. **Full-ranking metrics.** No negative-sampling shortcuts.
6. **Caches are disposable** (`artifacts/`, `data/` ignored by git); keep scripts
   deterministic so they can be regenerated.

## Known next steps (Phase 2–4)

- [ ] Add Amazon-Beauty as second dataset (sparser, harder cold-start)
- [ ] Dataset-agnostic loader for the CSV path (Amazon reviews.json.gz)
- [ ] Compare enriched code quality: code usage, code collision rate
- [ ] Add a "MostPop" baseline and a popularity-rank shuffle test
- [ ] Beam-search generation mode as an ablation of the exact scorer