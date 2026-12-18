import argparse
import os

import torch
from diffusers.utils import export_to_video, load_image
from optimum.rbln import RBLNCogVideoXImageToVideoPipeline

DEFAULT_PROMPT = (
    "An astronaut hatching from an egg, on the surface of the moon, the darkness and depth of space realised in "
    "the background. High quality, ultrarealistic detail and breath-taking movie-like camera shot."
)


def parsing_argument():
    parser = argparse.ArgumentParser(description="Run CogVideoX-5b-I2V")
    parser.add_argument(
        "--text",
        type=str,
        default=DEFAULT_PROMPT,
        help="(str) type, Text prompt for generation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="(int) type, Random seed for generation",
    )
    return parser.parse_args()


def main():
    args = parsing_argument()
    model_id = "zai-org/CogVideoX-5b-I2V"

    # Input image: the first frame the generated video starts from.
    image = load_image(
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"
    )

    # Load all pipeline compiled model
    pipe = RBLNCogVideoXImageToVideoPipeline.from_pretrained(
        model_id=os.path.basename(model_id),
        export=False,
        rbln_config={
            # The `rbln_config` is a dictionary used to pass configurations for the model and its submodules.
            # The `device` parameter specifies which device should be used for each submodule during runtime.
            #
            # Since CogVideoX consists of multiple submodules, loading them all onto a single device may
            # exceed its memory capacity. Therefore, when creating runtimes for each submodule, devices can
            # be divided and assigned for efficient memory utilization.
            #
            # For example — approximate per-submodule memory footprints (rebel-compiler 0.12.1), used to
            # plan the device assignment below. Assume ~15.7 GiB per device (e.g. RBLN-CA25):
            #   text_encoder   ~8.7 GiB
            #   transformer    ~4.2 GiB on device 0, ~2.0 GiB on the others (8 devices)
            #   vae            ~12.3 GiB (decoder and the image encoder)
            "text_encoder": {
                "device": 0,
            },
            "transformer": {
                "device": [0, 1, 2, 3, 4, 5, 6, 7],
            },
            "vae": {
                "device": 1,
            },
        },
    )

    print(f"Input prompt: {args.text}")

    # Generate video from the image and the text prompt
    video = pipe(
        image=image,
        prompt=args.text,
        use_dynamic_cfg=True,
        generator=torch.Generator().manual_seed(args.seed),
    ).frames[0]
    export_to_video(video, f"{os.path.basename(model_id)}.mp4", fps=8)


if __name__ == "__main__":
    main()
