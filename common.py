"""Shared helpers: prompt format, image loading/enhancement, model loading, answer parsing."""
import json
import re
from pathlib import Path

from PIL import Image

LETTERS = "ABCDEFGH"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MAX_SIDE = 448  # images are downscaled so a free Colab T4 GPU is enough


# ----------------------------------------------------------------------------- io
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------ prompts
def build_prompt(question, options):
    lines = [question] + [f"{LETTERS[i]}. {o}" for i, o in enumerate(options)]
    lines.append("Answer with the letter of the correct option only.")
    return "\n".join(lines)


def parse_answer(text, n_options):
    """Return the option letter found in the model output, or None if invalid."""
    valid = LETTERS[:n_options]
    match = re.fullmatch(r"(?:answer\s*:\s*)?\(?([A-H])\)?[.!]?", text.strip(), re.I)
    return match.group(1).upper() if match and match.group(1).upper() in valid else None


def load_questions(path):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("Question file is empty")
    for i, row in enumerate(rows, 1):
        options = row.get("options", [])
        if (not isinstance(options, list) or not 2 <= len(options) <= len(LETTERS)
                or any(not isinstance(o, str) or not o.strip() for o in options)
                or len(set(options)) != len(options)
                or row.get("answer") not in list(LETTERS[:len(options)])
                or not all(isinstance(row.get(k), str) and row[k].strip() for k in ("image", "question", "label"))):
            raise ValueError(f"Invalid question at row {i}")
        image = Path(row["image"])
        if not image.is_file():
            candidate = Path(path).parent / image
            if candidate.is_file():
                row["image"] = str(candidate)
            else:
                raise FileNotFoundError(image)
    return rows


# ------------------------------------------------------------------------- images
def _gray_world(arr):
    import numpy as np
    a = arr.astype(np.float32)
    means = a.reshape(-1, 3).mean(axis=0)
    gains = np.clip(means.mean() / np.maximum(means, 1e-6), 0.5, 3.0)
    return np.clip(a * gains, 0, 255).astype(np.uint8)


def _clahe(arr):
    import cv2
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def enhance_image(img, mode):
    """Simple underwater colour correction: gray-world white balance and/or CLAHE."""
    import numpy as np
    arr = np.array(img)
    if mode in ("gray_world", "both"):
        arr = _gray_world(arr)
    if mode in ("clahe", "both"):
        arr = _clahe(arr)
    return Image.fromarray(arr)


def load_image(path, enhance="none", max_side=MAX_SIDE):
    from PIL import ImageOps
    with Image.open(path) as source:
        img = ImageOps.exif_transpose(source).convert("RGB")
    img.thumbnail((max_side, max_side))
    if enhance != "none":
        img = enhance_image(img, enhance)
    return img


# ---------------------------------------------------------------------------- model
def load_model(model_id=MODEL_ID):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dtype, attn_implementation="sdpa").to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor, dtype


def chat_text(processor, prompt):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_answer(model, processor, image, prompt, max_new_tokens=12):
    import torch
    text = chat_text(processor, prompt)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return processor.decode(new_tokens, skip_special_tokens=True).strip()
