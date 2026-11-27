"""Check which box format a model uses.

Each image is sent twice, at its original size and resized to --small-size.
Prompts (--prompt):
  json:    asks for {"bbox_2d": [x1, y1, x2, y2]}, without saying which scale
  neutral: asks for "the bounding box", without any format, key or scale
For each hypothesis (scale x layout) we map the answer to original-image pixels
and compute the IoU with the label:
  scale  relative_1000: 0..1000 over the image | pixels: pixels of the image that was sent
  layout xyxy: [x1, y1, x2, y2]                | xywh: [x, y, width, height]

Usage: uv run scripts/check_box_format.py --model Qwen/Qwen3.5-2B --n 30 --prompt neutral
"""

import argparse
from statistics import mean

from openai import OpenAI

from boxbox.answers import parse_boxes
from boxbox.boxes import iou
from boxbox.data import image_to_data_url, load_image, load_items

PROMPTS = {
    "json": 'Locate "{expression}" in the image. Output its bounding box as JSON: {{"bbox_2d": [x1, y1, x2, y2]}}.',
    "neutral": 'Locate "{expression}" in the image and give its bounding box.',
}
HYPOTHESES = [(scale, layout) for scale in ("relative_1000", "pixels") for layout in ("xyxy", "xywh")]


def ask_box(client, model, image, expression, prompt):
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
                {"type": "text", "text": PROMPTS[prompt].format(expression=expression)},
            ],
        }],
        temperature=0.0,
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    text = response.choices[0].message.content
    boxes = parse_boxes(text)
    return (boxes[-1] if boxes else None), text


def to_pixels(box, hypothesis, sent_size, original_size):
    """Map a model box to original-image [x1, y1, x2, y2] pixels under one hypothesis."""
    scale, layout = hypothesis
    (sw, sh), (ow, oh) = sent_size, original_size
    if layout == "xywh":
        box = [box[0], box[1], box[0] + box[2], box[1] + box[3]]
    if scale == "relative_1000":
        sx, sy = ow / 1000, oh / 1000
    else:  # pixels of the sent image
        sx, sy = ow / sw, oh / sh
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--split", default="splits/val_300.jsonl")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--small-size", type=int, default=480)
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="json")
    parser.add_argument("--show-text", action="store_true", help="print the raw answer of the original-size image")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="unused")
    items = load_items(args.split)[: args.n]
    ious = {(size, h): [] for size in ("original", "small") for h in HYPOTHESES}
    ratios = []  # small-image coordinates / original-image coordinates
    n_no_box, n_bbox_2d_key = 0, 0

    for item in items:
        image = load_image(item)
        small = image.resize((args.small_size, args.small_size))
        answers = {}
        for size, img in (("original", image), ("small", small)):
            box, text = ask_box(client, args.model, img, item["expression"], args.prompt)
            answers[size] = box
            n_no_box += box is None
            n_bbox_2d_key += "bbox_2d" in (text or "")
            for h in HYPOTHESES:
                pixels = to_pixels(box, h, img.size, image.size) if box else None
                ious[(size, h)].append(iou(pixels, item["box"]) if pixels else 0.0)
            if size == "original" and args.show_text:
                print(f'--- {item["id"]} "{item["expression"]}"\n{text}')
        if answers["original"] and answers["small"]:
            big, sm = sum(answers["original"]), sum(answers["small"])
            if big > 0:
                ratios.append(sm / big)
        print(f'{item["id"]:>10} {item["size"]:>6} label={item["box"]} original={answers["original"]} small={answers["small"]}')

    n_answers = 2 * len(items)
    print(f"\n{len(items)} items, prompt '{args.prompt}'. {n_no_box}/{n_answers} answers without a 4-number box,"
          f" {n_bbox_2d_key}/{n_answers} use the key 'bbox_2d'.")
    print("Mean IoU with the label under each hypothesis:")
    for (size, (scale, layout)), values in ious.items():
        acc = mean(v >= 0.5 for v in values)
        print(f"  {size:>8} image, {scale:>13} {layout}: mean IoU {mean(values):.3f}, Acc@0.5 {acc:.2f}")
    if ratios:
        print(f"\nMedian ratio small/original coordinates: {sorted(ratios)[len(ratios) // 2]:.2f}"
              f" (1.00 = relative coordinates, {args.small_size / image.size[0]:.2f} = pixels)")


if __name__ == "__main__":
    main()
