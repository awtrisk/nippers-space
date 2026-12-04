"""Fetch high-resolution Pangram Space reference PNGs into `docs/assets/`, with optional local crop fallback."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import Request, urlopen
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets"

ASSETS = [
    (
        "https://pangram-public.s3.us-east-1.amazonaws.com/web/pangram-space/humanizer_dimensionality_reduction.png",
        "step_40_shot_2.png",
        (192, 556, 816, 802),
        "pangram_fig9_horseshoe.png",
    ),
    (
        "https://pangram-public.s3.us-east-1.amazonaws.com/web/pangram-space/15_tsne_3_1_vs_3_2_vs_3_3_2.png",
        "step_35_shot_1.png",
        (192, 108, 816, 326),
        "pangram_fig6_models_l40.png",
    ),
    (
        "https://pangram-public.s3.us-east-1.amazonaws.com/web/pangram-space/10a_humanizer_delta.png",
        "step_40_shot_1.png",
        (192, 474, 816, 798),
        "pangram_fig8_humanizer_gap.png",
    ),
]


def _download_png(url: str, out_path: Path) -> bool:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; nippers-space/1.0)"})
    try:
        with urlopen(req, timeout=20) as resp:
            if resp.status != 200:
                return False
            data = resp.read()
        out_path.write_bytes(data)
        with Image.open(out_path) as im:
            im.verify()
        return True
    except Exception as exc:
        print(f"Download failed for {url}: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Seeing in Pangram Space reference PNGs.")
    parser.add_argument("--fallback-dir", type=Path, default=None, help="Optional directory of full-page screenshots for fallback cropping")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for url, src_name, box, out_name in ASSETS:
        out_path = OUT_DIR / out_name
        if _download_png(url, out_path):
            with Image.open(out_path) as im:
                print(f"Downloaded {out_path} ({im.size[0]}x{im.size[1]})")
            continue

        if args.fallback_dir is None:
            raise RuntimeError(f"Download failed for {url} and no --fallback-dir was provided")
        src_path = args.fallback_dir / src_name
        if not src_path.exists():
            raise FileNotFoundError(f"Download failed and missing local fallback: {src_path}")
        with Image.open(src_path) as im:
            cropped = im.crop(box)
            cropped.save(out_path, optimize=True)
            print(f"Fallback cropped {out_path} ({cropped.size[0]}x{cropped.size[1]})")


if __name__ == "__main__":
    main()
