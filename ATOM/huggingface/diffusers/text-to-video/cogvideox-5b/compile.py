import os

import torch
from optimum.rbln import RBLNCogVideoXPipeline


def main():
    model_id = "zai-org/CogVideoX-5b"

    # CogVideoX-5b generates a 49-frame clip with a resolution of 480x720 pixels at 8 fps.
    height = 480
    width = 720
    num_frames = 49

    pipe = RBLNCogVideoXPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,  # the precision the model was trained with (model card)
        export=True,  # export PyTorch models to RBLN models with optimum
        rbln_config={
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "create_runtimes": False,
            "transformer": {
                "num_devices": 8,
            },
        },
    )

    # Save all compiled results to disk
    pipe.save_pretrained(os.path.basename(model_id))


if __name__ == "__main__":
    main()
