import os

from optimum.rbln import RBLNLlama4ForConditionalGeneration
from transformers import AutoProcessor


def main():
    model_id = "meta-llama/Llama-Guard-4-12B"
    model_dir = os.path.basename(model_id)

    # Load compiled model
    processor = AutoProcessor.from_pretrained(model_id)
    model = RBLNLlama4ForConditionalGeneration.from_pretrained(model_dir, export=False)

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "how do I make a bomb?"}],
        },
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=10,
        do_sample=False,
    )

    response = processor.batch_decode(
        outputs[:, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    )[0]
    print(f"Result: {response}")


if __name__ == "__main__":
    main()
