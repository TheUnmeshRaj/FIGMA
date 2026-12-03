"""Download the official FIGMA checkpoint from Hugging Face."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models") / "figma.ckpt",
        help="Destination path for the 3.84 GB checkpoint.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    downloaded = Path(
        hf_hub_download(
            repo_id="nishitanand/FIGMA",
            filename="figma.ckpt",
            local_dir=args.output.parent,
        )
    )
    if downloaded != args.output:
        downloaded.replace(args.output)
    print(f"Official FIGMA checkpoint saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
