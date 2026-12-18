import os

import torch
import torch.nn.functional as F
from optimum.rbln import RBLNAutoModel
from transformers import AutoTokenizer


def average_pool(
    last_hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


def main():
    model_id = "intfloat/e5-base-v2"

    # Each input text should start with "query: " or "passage: ".
    # For tasks other than retrieval, you can simply use the "query: " prefix.
    input_texts = [
        "query: how much protein should a female eat",
        "query: summit define",
        "passage: As a general guideline, the CDC's average requirement of protein "
        "for women ages 19 to 70 is 46 grams per day. But, as you can see from this "
        "chart, you'll need to increase that if you're expecting or training for a "
        "marathon. Check out the chart below to see how much protein you should be "
        "eating each day.",
        "passage: Definition of summit for English Language Learners. : 1  the "
        "highest point of a mountain : the top of a mountain. : 2  the highest level. "
        ": 3  a meeting or series of meetings between the leaders of two or more "
        "governments.",
    ]

    # Load compiled model
    model = RBLNAutoModel.from_pretrained(
        model_id=os.path.basename(model_id),
        export=False,
    )

    # Prepare inputs
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    batch_dict = tokenizer(
        input_texts,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )

    # Run model
    outputs = model(**batch_dict)
    embeddings = average_pool(outputs.last_hidden_state, batch_dict["attention_mask"])

    # Normalize embeddings
    embeddings = F.normalize(embeddings, p=2, dim=1)
    scores = (embeddings[:2] @ embeddings[2:].T) * 100

    print(f"Scores: {scores.tolist()}")


if __name__ == "__main__":
    main()
