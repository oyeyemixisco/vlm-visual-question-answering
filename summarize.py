"""Collect results/*.json into results/RESULTS.md (a table you can paste into the README)."""
import json
from pathlib import Path

files = sorted(p for p in Path("results").glob("*.json"))
lines = ["| run | adapter | enhancement | questions | accuracy | 95% CI | chance | invalid |",
         "|---|---|---|---|---|---|---|---|"]
for p in files:
    r = json.loads(p.read_text())
    if not {"adapter", "enhance", "n_questions", "accuracy", "ci95", "chance", "invalid_rate"} <= r.keys():
        continue
    tag = " (dry run, NOT a result)" if r.get("dry_run") else ""
    lines.append(f"| {p.stem}{tag} | {'random baseline' if r.get('dry_run') else 'LoRA' if r['adapter'] else 'none (zero-shot)'} | {r['enhance']} | "
                 f"{r['n_questions']} | {r['accuracy']:.1%} | {r['ci95'][0]:.1%}–{r['ci95'][1]:.1%} | {r['chance']:.0%} | {r['invalid_rate']:.1%} |")
Path("results").mkdir(exist_ok=True)
Path("results/RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
