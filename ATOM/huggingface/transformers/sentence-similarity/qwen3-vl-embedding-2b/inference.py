import os

import torch
import torch.nn.functional as F
from optimum.rbln import RBLNAutoModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor


def format_model_input(
    min_pixels,
    max_pixels,
    text=None,
    image=None,
    instruction="Represent the user's input.",
):
    content = []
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
    return [
        {"role": "system", "content": [{"type": "text", "text": instruction}]},
        {"role": "user", "content": content},
    ]


def main():
    model_id = "Qwen/Qwen3-VL-Embedding-2B"

    # Load compiled model
    model = RBLNAutoModel.from_pretrained(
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
    processor = AutoProcessor.from_pretrained(model_id, padding_side="right")
    max_length = 8192
    min_pixels = 4 * 32 * 32
    max_pixels = 1800 * 32 * 32

    queries = [
        {"text": "A woman playing with her dog on a beach at sunset."},
        {"text": "Pet owner training dog outdoors near water."},
        {"text": "Woman surfing on waves during a sunny day."},
        {"text": "City skyline view from a high-rise building at night."},
    ]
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
    embeddings = []
    for item in queries + documents:
        conversation = format_model_input(
            min_pixels, max_pixels, text=item.get("text"), image=item.get("image")
        )
        text = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        images, _ = process_vision_info(conversation, image_patch_size=16)
        inputs = processor(
            text=text,
            images=images,
            truncation=True,
            max_length=max_length,
            padding=True,
            do_resize=False,
            return_tensors="pt",
        )

        # The base model returns the final hidden states as `logits`; pool the last token
        hidden_states = model(**inputs).logits
        embeddings.append(hidden_states[0, inputs["attention_mask"][0].sum() - 1])

    embeddings = F.normalize(torch.stack(embeddings), p=2, dim=-1)
    scores = embeddings[: len(queries)] @ embeddings[len(queries) :].T

    # Show text and result
    print(f"Query: {queries}")
    print(f"Passage: {documents}")
    print(f"Score: {scores.tolist()}")


if __name__ == "__main__":
    main()
