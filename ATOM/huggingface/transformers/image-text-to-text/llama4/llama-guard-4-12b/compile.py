import os

from optimum.rbln import RBLNLlama4ForConditionalGeneration


def main():
    model_id = "meta-llama/Llama-Guard-4-12B"
    model_dir = os.path.basename(model_id)

    model = RBLNLlama4ForConditionalGeneration.from_pretrained(
        model_id,
        export=True,
        rbln_config={
            "language_model": {
                "num_devices": 8,
                "max_seq_len": 131_072,
                "attn_impl": "flash_attn",
                "kvcache_partition_len": 16_384,
            }
        },
    )
    model.save_pretrained(model_dir)


if __name__ == "__main__":
    main()
