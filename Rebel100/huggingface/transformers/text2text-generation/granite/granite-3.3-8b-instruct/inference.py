import argparse
import os

from optimum.rbln import RBLNAutoModelForCausalLM
from transformers import AutoTokenizer, set_seed


def parsing_argument():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--text",
        type=str,
        default="Redesign a common household item to make it more sustainable and user-friendly. "
        "Explain the changes and their benefits.",
        help="(str) type, text for generation",
    )
    return parser.parse_args()


def main():
    args = parsing_argument()
    model_id = "ibm-granite/granite-3.3-8b-instruct"

    # Load compiled model
    model = RBLNAutoModelForCausalLM.from_pretrained(
        model_id=os.path.basename(model_id),
        export=False,
        rbln_device=0,
    )

    # Prepare inputs
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    conv = [{"role": "user", "content": args.text}]
    inputs = tokenizer.apply_chat_template(
        conv,
        return_tensors="pt",
        thinking=True,
        return_dict=True,
        add_generation_prompt=True,
    )

    # Generate tokens
    set_seed(42)
    output_sequence = model.generate(
        **inputs,
        max_new_tokens=8192,
    )

    input_len = inputs["input_ids"].shape[-1]
    generated_texts = tokenizer.decode(
        output_sequence[0][input_len:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    # Show text and result
    print(f"Text: {args.text}")
    print(f"Result: {generated_texts}")


if __name__ == "__main__":
    main()
