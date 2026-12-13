# Underwater Visual Question Answering with Qwen3-VL

This project explores zero-shot visual question answering on underwater images. It compares Qwen3-VL responses on original images and images enhanced using Gray World colour correction and CLAHE. No fine-tuning is required.

## Setup

Python 3.11 is recommended. Create a fresh environment to avoid conflicts with other ML projects.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
streamlit run app.py
```

The first inference downloads Qwen3-VL-2B-Instruct. CUDA, Apple Silicon MPS and CPU are selected automatically. CPU inference may be slow; several GB of storage and substantial RAM are needed. Image enhancement does not need the model.

## Dashboard

- **Visual Question Answering:** upload a photograph, ask a question and compare answers on original and enhanced images.
- **Image Enhancement:** view and export Gray World, CLAHE and combined preprocessing.
- **Experimental Results:** evaluate a question manifest and view accuracy, per-class results and visual examples.

## Dataset and evaluation

Use labelled underwater photographs, e.g. [DeepScan](https://huggingface.co/datasets/fish-gang/deepscan-dataset). Check the dataset licence and group related video frames to avoid leakage. Put images in `data/raw/<class_name>/`. For the example below, use at least four classes and 40 unique images total. Adjust the split sizes to suit your data. The train split is simply reserved and is not used to fit Qwen.

```bash
python make_questions.py --n_train 8 --n_test 32 --seed 42
python compare.py --limit 4 --modes none both
python compare.py
```

Questions are generated from image-level labels, so this measures multiple-choice recognition rather than general VQA. You can also create your own JSONL manifest with `image`, `question`, `options` (2–8 choices), `answer` (letter A–H) and `label`. Run the same questions on each enhancement method. Invalid answers count as incorrect.

Single image (optional CLI):

```bash
python predict.py image.jpg "What organisms are visible?"
```

## Results

The dashboard saves image/answer comparisons and evaluation figures in `results/figures/`. Full metrics and predictions are in `results/comparison/metrics.json` and `results/comparison/predictions.csv`. Real model results are not bundled because model inference has not been executed during development.

The offline demo uses synthetic drawings and a random-answer control to verify the pipeline:

```bash
python -m pip install -r requirements-demo.txt pytest
python demo.py
python compare.py --questions data/demo/test.jsonl --dry-run --limit 8
python -m pytest -q
```

![Synthetic demonstration, not Qwen inference](results/figures/demo/evaluation_example.png)

![Random baseline, not Qwen accuracy](results/figures/demo/accuracy_comparison.png)

After running real inference, add these images to the README (only if you have permission to publish the input photos):

```markdown
![VQA comparison](results/figures/vqa_comparison.png)
![Enhancement comparison](results/figures/enhancement.png)
![Accuracy comparison](results/figures/accuracy_comparison.png)
![Accuracy by class](results/figures/per_class_accuracy.png)
```

Repeated runs overwrite these filenames. Keep separate copies if comparing different datasets. Do not commit raw datasets, model weights, secrets or photos you cannot redistribute.

## Limitations

Image enhancement can change colours and may not improve recognition. Generated answers can be incorrect. Exact duplicate removal does not eliminate correlated images. Real Qwen inference and the Streamlit browser interface still require local testing. The synthetic random baseline is not a model performance result.

## References

- [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [DeepScan dataset](https://huggingface.co/datasets/fish-gang/deepscan-dataset)

AI-assisted starter code and revisions were used during development.
