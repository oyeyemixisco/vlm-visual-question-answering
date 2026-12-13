"""Ask a free-form or multiple-choice question about one image."""
import argparse
from common import MODEL_ID, load_model, load_image, generate_answer, build_prompt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image')
    p.add_argument('question')
    p.add_argument('--options', nargs='+')
    p.add_argument('--model', default=MODEL_ID)
    p.add_argument('--enhance', choices=['none', 'gray_world', 'clahe', 'both'], default='none')
    p.add_argument('--max-new-tokens', type=int, default=128)
    a = p.parse_args()
    if a.options and not 2 <= len(a.options) <= 8:
        p.error('Provide 2–8 options')
    if a.max_new_tokens < 1:
        p.error('Token budget must be positive')
    prompt = build_prompt(a.question, a.options) if a.options else a.question
    image = load_image(a.image, a.enhance)
    model, processor, _ = load_model(a.model)
    print(generate_answer(model, processor, image, prompt, a.max_new_tokens))


if __name__ == '__main__':
    main()
