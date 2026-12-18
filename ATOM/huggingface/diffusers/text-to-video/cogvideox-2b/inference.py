import argparse
import os

import torch
from diffusers.utils import export_to_video
from optimum.rbln import RBLNCogVideoXPipeline

DEFAULT_PROMPT = (
    "A panda, dressed in a small, red jacket and a tiny hat, sits on a wooden stool in a serene bamboo forest. "
    "The panda's fluffy paws strum a miniature acoustic guitar, producing soft, melodic tunes. Nearby, a few other "
    "pandas gather, watching curiously and some clapping in rhythm. Sunlight filters through the tall bamboo, "
    "casting a gentle glow on the scene. The panda's face is expressive, showing concentration and joy as it plays. "
    "The background includes a small, flowing stream and vibrant green foliage, enhancing the peaceful and magical "
    "atmosphere of this unique musical performance."
)


def parsing_argument():
    parser = argparse.ArgumentParser(description="Run CogVideoX-2b")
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
    model_id = "zai-org/CogVideoX-2b"

    # Load all pipeline compiled model
    pipe = RBLNCogVideoXPipeline.from_pretrained(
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
            #   transformer    ~2.3 GiB on device 0, ~1.2 GiB on the others (8 devices)
            #   vae            ~12.0 GiB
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

    # Generate video from the text prompt
    video = pipe(
        prompt=args.text,
        guidance_scale=6,
        num_inference_steps=50,
        generator=torch.Generator().manual_seed(args.seed),
    ).frames[0]
    export_to_video(video, f"{os.path.basename(model_id)}.mp4", fps=8)


if __name__ == "__main__":
    main()
