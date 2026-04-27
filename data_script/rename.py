#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def get_episode_dirs(episodes_dir: Path) -> list[Path]:
    return sorted(
        [path for path in episodes_dir.iterdir() if path.is_dir() and path.name.startswith("episode_")],
        key=lambda path: int(path.name.split("_")[-1]),
    )


def renumber_episodes(episodes_dir: Path, start_index: int = 0, dry_run: bool = False) -> None:
    episode_dirs = get_episode_dirs(episodes_dir)
    if not episode_dirs:
        raise FileNotFoundError(f"No episode_* directories found under {episodes_dir}")

    temp_pairs: list[tuple[Path, Path]] = []
    final_pairs: list[tuple[Path, Path]] = []

    for offset, src in enumerate(episode_dirs):
        temp = episodes_dir / f"__tmp_episode_{offset:06d}"
        dst = episodes_dir / f"episode_{start_index + offset:06d}"
        temp_pairs.append((src, temp))
        final_pairs.append((temp, dst))

    print(f"episodes_dir={episodes_dir}")
    print(f"episode_count={len(episode_dirs)}")
    print(f"start_index={start_index}")
    print(f"dry_run={dry_run}")

    for src, temp in temp_pairs:
        print(f"temp rename: {src.name} -> {temp.name}")
        if not dry_run:
            src.rename(temp)

    for temp, dst in final_pairs:
        print(f"final rename: {temp.name} -> {dst.name}")
        if not dry_run:
            temp.rename(dst)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Renumber episode_* directories in order so they start from a chosen index."
    )
    parser.add_argument(
        "--episodes-dir",
        default="/root/autodl-tmp/task_2/episodes",
        help="Directory containing episode_* folders.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Starting index for renamed episode folders.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview renaming without modifying directories.",
    )
    args = parser.parse_args()

    renumber_episodes(
        episodes_dir=Path(args.episodes_dir).resolve(),
        start_index=args.start_index,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
