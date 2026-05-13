"""Prepare synthetic dataset for training and evaluation.

Run this script to regenerate the synthetic_data directory locally
after cloning the repository. The generated images are excluded from
Git via .gitignore to keep the repository lightweight.
"""

import argparse
from model import create_synthetic_data


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic Changsha Kiln character images."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1865,
        help="Number of synthetic character images to generate (default: 1865)",
    )
    parser.add_argument(
        "--num-scribes",
        type=int,
        default=50,
        help="Number of distinct simulated scribes (default: 50)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Size of generated square images (default: 224)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Preparing synthetic dataset...")
    print("=" * 60)

    image_paths, labels = create_synthetic_data(
        num_samples=args.num_samples,
        num_scribes=args.num_scribes,
        image_size=args.image_size,
    )

    print("\nDataset ready.")
    print(f"  Images: {len(image_paths)}")
    print(f"  Scribes: {len(set(labels))}")
    print(f"  Output dir: synthetic_data/")


if __name__ == "__main__":
    main()
