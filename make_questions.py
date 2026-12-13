"""Build a multiple-choice 'VQA' set from any image-classification dataset arranged as
data/raw/<class_name>/<image files>. Train and test images never overlap."""
import argparse
import random
import hashlib
from pathlib import Path

from common import write_jsonl
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
QUESTION = "Which marine organism or category is shown in this underwater image?"


def pretty(name):
    return name.replace("_", " ").replace("-", " ").strip().lower()


def round_robin(per_class, n, rng):
    """Take n items spread as evenly as possible over the classes."""
    picked, classes = [], sorted(per_class)
    while len(picked) < n and any(per_class[c] for c in classes):
        rng.shuffle(classes)
        for c in classes:
            if per_class[c] and len(picked) < n:
                picked.append((per_class[c].pop(), c))
    return picked


def make_rows(items, class_names, n_options, rng):
    rows = []
    for path, cls in items:
        distractors = rng.sample([c for c in class_names if c != cls], n_options - 1)
        options = distractors + [cls]
        rng.shuffle(options)
        rows.append({
            "image": str(path),
            "question": QUESTION,
            "options": [pretty(o) for o in options],
            "answer": "ABCDEFGH"[options.index(cls)],
            "label": pretty(cls),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--n_train", type=int, default=600)
    ap.add_argument("--n_options", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not 2 <= args.n_options <= 8 or min(args.n_train, args.n_test) < 1:
        ap.error("Use 2–8 options and positive split sizes")
    rng = random.Random(args.seed)
    seen = {}
    per_class = {}
    for d in sorted(Path(args.data).iterdir()):
        if d.is_dir() and not d.name.startswith("."):
            files = sorted(p for p in d.rglob("*") if p.suffix.lower() in EXT)
            clean = []
            for path in files:
                if path.name.startswith("."):
                    continue
                try:
                    with Image.open(path) as im:
                        digest = hashlib.sha256(im.convert("RGB").tobytes() + str(im.size).encode()).hexdigest()
                except (OSError, ValueError):
                    print(f"Skipping unreadable image: {path}")
                    continue
                if digest in seen:
                    if seen[digest] != d.name:
                        raise ValueError(f"Duplicate image with conflicting labels: {path}")
                    continue
                seen[digest] = d.name
                clean.append(path)
            if clean:
                rng.shuffle(clean)
                per_class[d.name] = clean
    class_names = sorted(per_class)
    if len(class_names) < args.n_options:
        raise SystemExit(f"Need at least {args.n_options} classes, found {len(class_names)}.")
    print(f"{len(class_names)} classes, {sum(len(v) for v in per_class.values())} images")

    if any(len(v) < 2 for v in per_class.values()):
        raise ValueError("Each class needs at least two unique images")
    if min(args.n_test, args.n_train) < len(class_names):
        raise ValueError("Each split needs at least one image per class")
    if len(set(map(pretty, class_names))) != len(class_names):
        raise ValueError("Class names collide after normalisation")
    # Reserve one training image per class before sampling the test split.
    reserved = [(per_class[c].pop(), c) for c in class_names]
    test_items = round_robin(per_class, args.n_test, rng)
    train_items = reserved + round_robin(per_class, args.n_train - len(reserved), rng)
    rng.shuffle(train_items)
    if len(test_items) != args.n_test or len(train_items) != args.n_train:
        raise ValueError("Not enough unique images for requested split sizes")
    write_jsonl(Path(args.out_dir) / "test.jsonl", make_rows(test_items, class_names, args.n_options, rng))
    write_jsonl(Path(args.out_dir) / "train.jsonl", make_rows(train_items, class_names, args.n_options, rng))
    print(f"wrote {len(test_items)} test and {len(train_items)} train questions to {args.out_dir}/")


if __name__ == "__main__":
    main()
