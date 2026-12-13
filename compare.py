"""Run the same questions on original and enhanced images using one loaded model."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from common import MODEL_ID, LETTERS, build_prompt, generate_answer, load_image, load_model, load_questions, parse_answer
from visual_results import MODES, save_evaluation_charts, save_comparison


def compare_questions(rows, answer_fn, modes=MODES, out='results/comparison', dry_run=False, progress=None, figures='results/figures'):
    if not rows or not modes or any(m not in MODES for m in modes):
        raise ValueError('Provide questions and valid enhancement modes')
    out, figures = Path(out), Path(figures)
    out.mkdir(parents=True, exist_ok=True)
    results, predictions = [], []
    example_images, example_answers = {}, {}
    for mode in modes:
        rng = random.Random(42)  # paired random control, not a model
        correct_by_class = defaultdict(list)
        mode_predictions = []
        for i, row in enumerate(rows):
            image = load_image(row['image'], mode)
            prompt = build_prompt(row['question'], row['options'])
            raw = rng.choice(LETTERS[:len(row['options'])]) if dry_run else answer_fn(image, prompt, 16)
            pred = parse_answer(raw, len(row['options']))
            correct = int(pred == row['answer'])
            correct_by_class[row['label']].append(correct)
            record = dict(mode=mode, image=row['image'], question=row['question'], label=row['label'], options=json.dumps(row['options']), answer=row['answer'], raw_output=raw, prediction=pred or '', correct=correct)
            mode_predictions.append(record)
            if i == 0:
                example_images[mode] = image
                example_answers[mode] = f'Output: {raw}\nReference: {row["answer"]}. {row["options"][LETTERS.index(row["answer"])]}'
            if progress:
                progress(len(predictions)+i+1, len(rows)*len(modes), mode)
        n = len(rows)
        results.append(dict(model='random' if dry_run else MODEL_ID, dry_run=dry_run, enhance=mode, n_questions=n,
                            accuracy=sum(p['correct'] for p in mode_predictions)/n,
                            invalid_rate=sum(not p['prediction'] for p in mode_predictions)/n,
                            chance=sum(1/len(r['options']) for r in rows)/n,
                            per_class_accuracy={k:sum(v)/len(v) for k,v in sorted(correct_by_class.items())},
                            per_class_count={k:len(v) for k,v in sorted(correct_by_class.items())}))
        predictions.extend(mode_predictions)
    (out/'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    with (out/'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(predictions[0])); w.writeheader(); w.writerows(predictions)
    save_evaluation_charts(results, figures)
    save_comparison(example_images, build_prompt(rows[0]['question'], rows[0]['options']), example_answers,
                    figures/'evaluation_example.png', 'Random baseline — not Qwen' if dry_run else 'Qwen3-VL')
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--questions',default='data/test.jsonl')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.limit<0: p.error('Limit cannot be negative')
    rows=load_questions(a.questions)
    if a.limit: rows=rows[:a.limit]
    answer=None
    if not a.dry_run:
        model,processor,_=load_model()
        answer=lambda im,q,n: generate_answer(model,processor,im,q,n)
    suffix='demo' if a.dry_run else 'comparison'
    figures='results/figures/demo' if a.dry_run else 'results/figures'
    results=compare_questions(rows,answer,a.modes,'results/'+suffix,a.dry_run,
                              lambda i,n,m:print(f'[{i}/{n}] {m}',flush=True),figures)
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
