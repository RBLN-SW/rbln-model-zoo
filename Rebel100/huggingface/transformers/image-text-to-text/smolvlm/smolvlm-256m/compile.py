import os

from optimum.rbln import RBLNAutoModelForImageTextToText


def main():
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    model = RBLNAutoModelForImageTextToText.from_pretrained(
        model_id,
        export=True,
        rbln_config={
            "text_model": {
                "batch_size": 1,
                "max_seq_len": 8_192,  # default "max_position_embeddings"
                "num_devices": 1,
                "use_inputs_embeds": True,
            },
        },
    )

    # Save compiled results to disk
    model.save_pretrained(os.path.basename(model_id))


if __name__ == "__main__":
    main()
