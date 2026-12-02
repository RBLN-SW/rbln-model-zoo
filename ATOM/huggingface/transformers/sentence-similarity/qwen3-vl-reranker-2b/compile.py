import os

from optimum.rbln import RBLNAutoModelForImageTextToText


def main():
    model_id = "Qwen/Qwen3-VL-Reranker-2B"

    # Compile and export
    model = RBLNAutoModelForImageTextToText.from_pretrained(
        model_id=model_id,
        export=True,  # export a PyTorch model to RBLN model with optimum
        rbln_config={
            # Maximum number of patches per image for the vision encoder
            "visual": {"max_seq_len": 16384, "num_devices": 8},
            "num_devices": 8,
            "max_seq_len": 81_920,
            "attn_impl": "flash_attn",
            "kvcache_partition_len": 16_384,  # Length of KV cache partitions for flash attention
            "phases": ["prefill"],
        },
    )

    # Save compiled results to disk
    model.save_pretrained(os.path.basename(model_id))


if __name__ == "__main__":
    main()
