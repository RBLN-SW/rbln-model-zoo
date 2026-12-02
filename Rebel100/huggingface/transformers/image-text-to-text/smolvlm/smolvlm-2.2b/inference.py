import os

from optimum.rbln import RBLNAutoModelForImageTextToText
from transformers import AutoProcessor
from transformers.image_utils import load_image


def main():
    model_id = "HuggingFaceTB/SmolVLM-Instruct"
    model_dir = os.path.basename(model_id)

    # Load compiled model
    processor = AutoProcessor.from_pretrained(model_id)
    model = RBLNAutoModelForImageTextToText.from_pretrained(
        model_dir,
        export=False,
        rbln_config={
            # The `device` parameter specifies the device allocation for each submodule during runtime.
            # As SmolVLM consists of multiple submodules, loading them all onto a single device may exceed its memory capacity, especially as the batch size increases.
            # By distributing submodules across devices, memory usage can be optimized for efficient runtime performance.
            "vision_model": {
                "device": 0,
            },
            "text_model": {
                "device": 0,
            },
        },
    )

    # Load images
    image1 = load_image(
        "https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg"
    )
    image2 = load_image(
        "https://huggingface.co/spaces/merve/chameleon-7b/resolve/main/bee.jpg"
    )

    # Create input messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": "Can you describe the two images?"},
            ],
        },
    ]

    # Prepare inputs
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image1, image2], return_tensors="pt")

    # Generate outputs
    generated_ids = model.generate(**inputs, max_new_tokens=500)
    generated_texts = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )

    print(f"Result: {generated_texts[0]}")


if __name__ == "__main__":
    main()
