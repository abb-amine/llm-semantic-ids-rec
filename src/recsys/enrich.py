"""LLM-based item enrichment (Phase 2, our method's core contribution).

Turns a sparse metadata string ("title . Genres: drama, romance") into a
rich, preference-grounded description that captures *why someone would want
this item* — the signal semantic IDs need but cold-start items lack.

Design notes:
- ONE offline pass; results cached to JSONL (never call the LLM at train time).
- Deterministic-ish: temperature 0.0.
- Robust: per-item try/except, resumable cache, failure records logged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROMPT_TEMPLATE = """You are helping build a recommender system. Write a short, \
faithful description of the item below that would help match it to a user's \
preferences. Focus on: themes, mood, audience, and what kind of person would \
enjoy it. Do NOT invent plot details or facts not implied by the metadata.

Title: {title}
Genres/categories: {genres}

Write 2-3 sentences. Description:"""


def build_prompt(title: str, genres: str) -> str:
    return PROMPT_TEMPLATE.format(title=title or "Unknown", genres=genres or "unspecified")


class ItemEnricher:
    """Wraps a HF causal LM (default: Qwen2.5-7B-Instruct) for item enrichment."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        max_new_tokens: int = 180,
        device: str | None = None,
        use_4bit: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[enrich] loading {model_name} on {self.device} (4bit={use_4bit})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        kwargs: dict = {"device_map": "auto"}
        if use_4bit and self.device == "cuda":
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
            except ImportError:
                print("[enrich] bitsandbytes not installed -> loading in fp16")
                kwargs["torch_dtype"] = torch.float16
        else:
            kwargs["torch_dtype"] = torch.float16 if self.device == "cuda" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

    def enrich_one(self, title: str, genres: str) -> str:
        messages = [
            {"role": "system", "content": "You write concise item descriptions for recommenders."},
            {"role": "user", "content": build_prompt(title, genres)},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)
        out = self.model.generate(
            inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,  # deterministic
            temperature=None,
            top_p=None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)
        return text.strip()


def enrich_dataset(
    items: pd.DataFrame,
    cache_path: str | Path,
    enricher: ItemEnricher | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Enrich every item, resuming from `cache_path` (JSONL: {item_id, enriched}).

    Returns the items DataFrame with an added `text_enriched` column.
    Falls back to the original text for items whose enrichment failed.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cache: dict[int, str | None] = {}
    if resume and cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                cache[int(rec["item_id"])] = rec.get("enriched")

    todo = [row for row in items.itertuples(index=False) if int(row.item_id) not in cache]
    if todo:
        enricher = enricher or ItemEnricher()
        with open(cache_path, "a", encoding="utf-8") as f:
            for row in tqdm(todo, desc="enriching items"):
                try:
                    text = enricher.enrich_one(row.title, row.genres)
                    if not text or len(text) < 10:
                        text = None
                except Exception as exc:  # noqa: BLE001 — record and continue
                    print(f"[enrich] failed on item {row.item_id}: {exc}")
                    text = None
                cache[int(row.item_id)] = text
                f.write(json.dumps({"item_id": int(row.item_id), "enriched": text}) + "\n")
                f.flush()

    out = items.copy()
    out["text_enriched"] = [
        cache.get(int(i)) or t for i, t in zip(out["item_id"], out["text"])
    ]
    n_fail = sum(1 for v in cache.values() if v is None)
    print(f"[enrich] done: {len(out)} items, {n_fail} fell back to content-only text")
    return out
