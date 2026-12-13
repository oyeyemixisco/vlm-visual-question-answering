# Vision-Language Models for Visual Question Answering and Scene Understanding

This project explores zero-shot visual question answering (VQA) with Qwen3-VL-2B-Instruct. Underwater photographs are used as a case study to investigate how image preprocessing affects object recognition and scene descriptions in challenging visual conditions.

<img width="3584" height="2680" alt="Screenshot 2026-12-13 at 23 27 47" src="https://github.com/user-attachments/assets/53e4df79-6903-42c2-b0be-1859febb24e2" />


## Method

- Generate answers from images and natural-language questions using a pretrained vision-language model.
- Compare original images with Gray World colour correction, CLAHE (contrast enhancement), and their combination.
- Evaluate multiple-choice recognition using labelled images and compare accuracy across preprocessing methods.

No model fine-tuning is performed.

## Dataset

A small subset of [DeepScan](https://huggingface.co/datasets/fish-gang/deepscan-dataset) is used for quantitative evaluation. Multiple-choice questions are generated from image-level class labels. Additional underwater photographs are used for qualitative scene understanding examples.

## Setup

Python 3.11 is recommended. A CUDA-enabled environment such as Google Colab is useful for model inference.

```bash
python -m pip install -r requirements.txt pytest
streamlit run app.py
```

Model weights are downloaded on the first inference. The dashboard supports image upload, question answering, image enhancement and experimental result visualisation.

## Evaluation

Place labelled images in `data/raw/<class_name>/`. For a subset of 40 unique images across four classes, run:

```bash
python make_questions.py --n_train 8 --n_test 32 --seed 42
python compare.py --modes none gray_world clahe both
```

The eight reserved images are not used to train the model. Metrics and predictions are saved in `results/comparison/` and figures in `results/figures/`.

[Evaluation metrics](results/comparison/metrics.json) | [Predictions](results/comparison/predictions.csv)

![Accuracy comparison] <img width="1120" height="560" alt="accuracy_comparison" src="https://github.com/user-attachments/assets/5ef37b4f-b1b3-4f7f-9058-10556acc7640" />


## Qualitative results

### Example 1: Underwater scene

<img width="1154" height="831" alt="image" src="https://github.com/user-attachments/assets/e7216dc4-4e2e-4a67-a0c2-08ba4a5e6cd3" />


### Example 2: Marine animal recognition

<img width="1136" height="743" alt="image" src="https://github.com/user-attachments/assets/97ad0d1a-eafe-4dad-9986-4b74507ec391" />


## Limitations

Image enhancement can change model responses without necessarily improving recognition accuracy. The quantitative experiment measures multiple-choice recognition, not general open-ended VQA accuracy. A larger annotated dataset and more controlled evaluation would help assess these effects.

## Tests

```bash
python -m pip install -r requirements-demo.txt pytest
python -m pytest -q
```

## References

- [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [DeepScan dataset](https://huggingface.co/datasets/fish-gang/deepscan-dataset)

