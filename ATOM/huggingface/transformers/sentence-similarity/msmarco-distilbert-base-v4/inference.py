import os

import torch
from optimum.rbln import RBLNAutoModel
from transformers import AutoTokenizer


# Mean Pooling - Take attention mask into account for correct averaging
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    )
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


def main():
    model_id = "sentence-transformers/msmarco-distilbert-base-v4"
    sentences = ["This is an example sentence", "Each sentence is converted"]

    # Load compiled model
    model = RBLNAutoModel.from_pretrained(
        model_id=os.path.basename(model_id),
        export=False,
    )

    # Tokenize to the compiled fixed shape (rbln_batch_size=2, rbln_max_seq_len=512).
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    encoded_input = tokenizer(
        sentences,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        model_output = model(**encoded_input)

    sentence_embeddings = mean_pooling(model_output, encoded_input["attention_mask"])
    print(f"Sentence embeddings: {sentence_embeddings.tolist()}")


if __name__ == "__main__":
    main()
