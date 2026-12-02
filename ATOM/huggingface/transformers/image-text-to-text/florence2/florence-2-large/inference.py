import os

import requests
from optimum.rbln import RBLNAutoModelForImageTextToText
from PIL import Image
from transformers import AutoProcessor


def main():
    model_id = "florence-community/Florence-2-large"

    processor = AutoProcessor.from_pretrained(os.path.basename(model_id))
    model = RBLNAutoModelForImageTextToText.from_pretrained(
        model_id=os.path.basename(model_id), export=False
    )

    url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
    image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
    task_prompt = "<CAPTION>"
    inputs = processor(text=task_prompt, images=image, return_tensors="pt")

    generated_ids = model.generate(
        **inputs, max_new_tokens=32, num_beams=1, do_sample=False
    )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    result = processor.post_process_generation(
        generated_text, task=task_prompt, image_size=image.size
    )
    print(f"Result: {result}")


if __name__ == "__main__":
    main()
