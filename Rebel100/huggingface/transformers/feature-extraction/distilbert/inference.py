import argparse
import os

import torch
from optimum.rbln import RBLNAutoModel
from transformers import AutoTokenizer


def parsing_argument():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--text",
        type=str,
        default="Replace me by any text you'd like.",
        help="(str) type, text to extract features from",
    )
    return parser.parse_args()


def main():
    args = parsing_argument()
    model_id = "distilbert/distilbert-base-uncased"

    # Load compiled model
    model = RBLNAutoModel.from_pretrained(
        model_id=os.path.basename(model_id),
        export=False,
    )

    # Tokenize to the compiled fixed sequence length (rbln_max_seq_len=512).
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    encoded_input = tokenizer(
        args.text,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = model(**encoded_input)

    # Contextualized token embeddings; the first token is [CLS].
    last_hidden_state = output.last_hidden_state
    print(f"Text: {args.text}")
    print(f"Last hidden state shape: {list(last_hidden_state.shape)}")
    print(f"CLS embedding: {last_hidden_state[0, 0].tolist()}")


if __name__ == "__main__":
    main()
