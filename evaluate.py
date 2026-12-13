"""Evaluate Qwen3-VL on the multiple-choice questions (zero-shot)."""
import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from common import (LETTERS, MODEL_ID, build_prompt, generate_answer, load_image, load_model,
                    parse_answer, load_questions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="data/test.jsonl")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--enhance", default="none", choices=["none", "gray_world", "clahe", "both"])
    ap.add_argument("--out", default="results/zero_shot.json")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N questions (smoke test)")
    ap.add_argument("--max_new_tokens", type=int, default=12)
    ap.add_argument("--dry_run", action="store_true", help="random answers, no model (tests the pipeline only)")
    args = ap.parse_args()

    rows = load_questions(args.questions)
    if args.limit < 0 or args.max_new_tokens < 1:
        ap.error("Invalid limit or token budget")
    if args.limit:
        rows = rows[: args.limit]
    model = processor = None
    if not args.dry_run:
        model, processor, _ = load_model(args.model)

    rng = random.Random(0)
    preds, t0 = [], time.time()
    for i, row in enumerate(rows):
        n = len(row["options"])
        prompt = build_prompt(row["question"], row["options"])
        if args.dry_run:
            raw = rng.choice(LETTERS[:n])
        else:
            raw = generate_answer(model, processor, load_image(row["image"], args.enhance), prompt, args.max_new_tokens)
        pred = parse_answer(raw, n)
        preds.append({"image": row["image"], "label": row["label"], "answer": row["answer"],
                      "question": row["question"], "options": json.dumps(row["options"]), "raw_output": raw, "prediction": pred or "", "correct": int(pred == row["answer"])})
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            acc = sum(p["correct"] for p in preds) / len(preds)
            print(f"[{i + 1}/{len(rows)}] running accuracy {acc:.3f}  ({time.time() - t0:.0f}s)")

    n = len(preds)
    acc = sum(p["correct"] for p in preds) / n
    z = 1.96
    center = (acc + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/(1+z*z/n)
    per_class = defaultdict(list)
    for p in preds:
        per_class[p["label"]].append(p["correct"])
    result = {
        "model": args.model,
        "adapter": None,
        "enhance": args.enhance,
        "dry_run": args.dry_run,
        "n_questions": n,
        "accuracy": round(acc, 4),
        "ci95": [round(max(0, center-half), 4), round(min(1, center+half), 4)],
        "questions": args.questions,
        "chance": round(sum(1 / len(r["options"]) for r in rows) / n, 4),
        "invalid_rate": round(sum(p["prediction"] == "" for p in preds) / n, 4),
        "per_class_accuracy": {k: round(sum(v) / len(v), 4) for k, v in sorted(per_class.items())},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out.with_suffix(".predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    print(json.dumps({k: v for k, v in result.items() if k != "per_class_accuracy"}, indent=2))


if __name__ == "__main__":
    main()
