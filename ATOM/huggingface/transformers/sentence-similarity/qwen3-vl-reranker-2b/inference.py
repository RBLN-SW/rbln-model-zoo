import os

import torch
from optimum.rbln import RBLNAutoModelForImageTextToText
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor


def format_mm_content(min_pixels, max_pixels, text=None, image=None, prefix="<Query>:"):
    content = [{"type": "text", "text": prefix}]
    if image:
        content.append(
            {
                "type": "image",
                "image": image,
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
            }
        )
    if text:
        content.append({"type": "text", "text": text})
    return content


def format_mm_instruction(instruction, query, document, min_pixels, max_pixels):
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".',
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"<Instruct>: {instruction}"},
                *format_mm_content(
                    min_pixels,
                    max_pixels,
                    query.get("text"),
                    query.get("image"),
                    "<Query>:",
                ),
                *format_mm_content(
                    min_pixels,
                    max_pixels,
                    document.get("text"),
                    document.get("image"),
                    "\n<Document>:",
                ),
            ],
        },
    ]


def main():
    model_id = "Qwen/Qwen3-VL-Reranker-2B"

    # Load compiled model
    model = RBLNAutoModelForImageTextToText.from_pretrained(
        model_id=os.path.basename(model_id),
        export=False,
        rbln_config={
            "visual": {
                "device": [0, 1, 2, 3, 4, 5, 6, 7],
            },
            "device": [0, 1, 2, 3, 4, 5, 6, 7],
        },
    )

    # Prepare inputs
    processor = AutoProcessor.from_pretrained(model_id, padding_side="left")
    token_true_id = processor.tokenizer.get_vocab()["yes"]
    token_false_id = processor.tokenizer.get_vocab()["no"]
    min_pixels = 4 * 32 * 32
    max_pixels = 1280 * 32 * 32

    instruction = "Retrieval relevant image or text with user's query"
    query = {"text": "A woman playing with her dog on a beach at sunset."}
    documents = [
        {
            "text": "A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust."
        },
        {
            "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
        },
        {
            "text": "A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust.",
            "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
        },
    ]

    # run model
    scores = []
    for document in documents:
        pair = format_mm_instruction(
            instruction, query, document, min_pixels, max_pixels
        )
        text = processor.apply_chat_template(
            pair, add_generation_prompt=True, tokenize=False
        )
        images, _ = process_vision_info(pair, image_patch_size=16)
        inputs = processor(
            text=text,
            images=images,
            padding=True,
            do_resize=False,
            return_tensors="pt",
        )

        # sigmoid(logit_yes - logit_no), i.e. the binary "yes" vs "no" score
        logits = model(**inputs).logits[0, -1]
        score = torch.sigmoid(logits[token_true_id] - logits[token_false_id])
        scores.append(score.item())

    # Show text and result
    print(f"Query: {query}")
    print(f"Passage: {documents}")
    print(f"Score: {scores}")


if __name__ == "__main__":
    main()
