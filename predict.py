#!/usr/bin/env python3
"""MBAX 6418 Final Exam — standalone AI-involvement predictor.

Loads the base model identified in the submitted adapter_config.json plus the
submitted LoRA adapter (model_dir), applies the same input formatting used in
training, and produces a probability of AI involvement (p_ai) from the token
probabilities of the answer words "AI" and "Human". Writes exactly
essay_id, predicted_label, p_ai (label = 1 when p_ai >= 0.5).

Usage:
    python predict.py --model-dir model/ --input evaluation.csv --output predictions.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEFAULT_BASE = "unsloth/Qwen2.5-3B-Instruct-unsloth-bnb-4bit"

SYSTEM_PROMPT = (
    "You are an essay authorship detector. Given a writing prompt and an essay, "
    "decide whether the essay was written entirely by a human or contains AI "
    "involvement (fully AI-written or a human/AI mix). "
    "Answer with exactly one word: Human or AI."
)


def make_user_text(prompt: str, essay: str) -> str:
    return (f"Writing prompt: {prompt}\n\nEssay:\n{essay}\n\n"
            f"Answer with exactly one word: Human or AI.")


def p_ai_from_logits(logits: torch.Tensor, tokenizer, top_k: int = 1024) -> float:
    """Probability the model assigns to the answer being 'AI' vs 'Human'.

    Sums softmax mass over top-k vocabulary tokens whose decoded form starts
    with 'ai' / 'human' (leading space stripped), then normalizes.
    """
    with torch.no_grad():
        topk = torch.topk(logits, min(top_k, logits.size(-1)))
        probs = torch.softmax(topk.values, dim=-1)
    p_ai = 0.0
    p_human = 0.0
    tokens = tokenizer.convert_ids_to_tokens(topk.indices.tolist())
    for p, tok in zip(probs.tolist(), tokens):
        t = str(tok).lstrip("Ġ").lower()
        if t.startswith("ai"):
            p_ai += p
        elif t.startswith("human"):
            p_human += p
    total = p_ai + p_human
    if total == 0.0:
        return 0.5  # no matching tokens; caller may fall back to generation
    return p_ai / total


def load_model(model_dir: str):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_config_path = Path(model_dir) / "adapter_config.json"
    base_id = DEFAULT_BASE
    if adapter_config_path.exists():
        base_id = json.loads(adapter_config_path.read_text()).get(
            "base_model_name_or_path", base_id)

    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32

    print(f"[predict] base model: {base_id}", flush=True)
    print(f"[predict] device: {'CUDA' if use_cuda else 'CPU'} | dtype: {dtype}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        base_id, device_map="auto", torch_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Keep RIGHT padding: answer position = attention_mask.sum() - 1 (last real
    # token). Left padding would shift real tokens and break that indexing when
    # batching — the notebook's in-memory scorer uses the same right-pad rule.
    tokenizer.padding_side = "right"

    print(f"[predict] loading adapter from {model_dir}", flush=True)
    model = PeftModel.from_pretrained(model, model_dir)
    model.eval()
    return model, tokenizer


def predict(model, tokenizer, df: pd.DataFrame, batch_size: int = 4) -> pd.DataFrame:
    convs = []
    for _, row in df.iterrows():
        convs.append([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": make_user_text(str(row.get("prompt", "")), str(row["essay"]))},
        ])
    texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
             for c in convs]

    p_ais = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                        max_length=2048)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        logits = out.logits  # [B, T, V]
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        for b, li in enumerate(last_idx.tolist()):
            p_ais.append(p_ai_from_logits(logits[b, li], tokenizer))
        del out, enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Generation fallback only where the token-prob method had no match (p=0.5).
    for j, p in enumerate(p_ais):
        if p != 0.5:
            continue
        enc = tokenizer(texts[j], return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=8, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        answer = tokenizer.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
        p_ais[j] = 0.99 if answer.startswith("ai") else (0.01 if answer.startswith("human") else 0.5)

    out = pd.DataFrame({
        "essay_id": df["essay_id"].values,
        "predicted_label": (np.array(p_ais) >= 0.5).astype(int),
        "p_ai": np.round(p_ais, 6),
    })
    return out


def main():
    ap = argparse.ArgumentParser(description="AI-involvement essay predictor (MBAX 6418 final).")
    ap.add_argument("--model-dir", required=True, help="Directory with adapter_model.safetensors + adapter_config.json")
    ap.add_argument("--input", required=True, help="Input CSV: essay_id, prompt_id, prompt, essay")
    ap.add_argument("--output", required=True, help="Output CSV path (essay_id, predicted_label, p_ai)")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    required = {"essay_id", "essay"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"[predict] input CSV missing columns: {sorted(missing)}")

    model, tokenizer = load_model(args.model_dir)
    out = predict(model, tokenizer, df, batch_size=args.batch_size)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    dist = out["predicted_label"].value_counts().sort_index()
    print(f"[predict] wrote {len(out)} rows -> {out_path}", flush=True)
    print(f"[predict] label counts: {dist.to_dict()}", flush=True)
    print(f"[predict] p_ai range: {out.p_ai.min():.4f} .. {out.p_ai.max():.4f}", flush=True)


if __name__ == "__main__":
    main()
