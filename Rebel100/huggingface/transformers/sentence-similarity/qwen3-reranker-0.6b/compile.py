import os

from optimum.rbln import RBLNAutoModelForCausalLM


def main():
    model_id = "Qwen/Qwen3-Reranker-0.6B"

    # Compile and export
    model = RBLNAutoModelForCausalLM.from_pretrained(
        model_id=model_id,
        export=True,  # export a PyTorch model to RBLN model with optimum
        rbln_batch_size=2,
        rbln_max_seq_len=40_960,  # default "max_position_embeddings"
        rbln_num_devices=1,
        rbln_attn_impl="flash_attn",
        rbln_kvcache_partition_len=8_192,  # Length of KV cache partitions for flash attention
        rbln_phases=["prefill"],
    )

    # Save compiled results to disk
    model.save_pretrained(os.path.basename(model_id))


if __name__ == "__main__":
    main()
