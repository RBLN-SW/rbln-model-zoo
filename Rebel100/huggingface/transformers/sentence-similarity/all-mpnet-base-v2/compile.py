import os

from optimum.rbln import RBLNAutoModel


def main():
    model_id = "sentence-transformers/all-mpnet-base-v2"

    model = RBLNAutoModel.from_pretrained(
        model_id=model_id,
        export=True,
        rbln_batch_size=2,
        rbln_max_seq_len=512,
    )
    model.save_pretrained(os.path.basename(model_id))


if __name__ == "__main__":
    main()
