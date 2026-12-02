import os

from optimum.rbln import RBLNAutoModelForImageTextToText


def main():
    model_id = "florence-community/Florence-2-large"
    model = RBLNAutoModelForImageTextToText.from_pretrained(
        model_id,
        export=True,
        rbln_config={
            "batch_size": 1,
            "enc_max_seq_len": 640,
            "dec_max_seq_len": 64,
        },
    )
    model.save_pretrained(os.path.basename(model_id))


if __name__ == "__main__":
    main()
