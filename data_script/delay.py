#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def update_episode(episode_dir: Path, dry_run: bool = False) -> tuple[int, int]:
    frame_dirs = sorted(
        p for p in episode_dir.iterdir() if p.is_dir() and p.name.startswith("frame_")
    )
    if not frame_dirs:
        return 0, 0

    states = []
    for frame_dir in frame_dirs:
        state_path = frame_dir / "robot_state.json"
        if not state_path.exists():
            raise FileNotFoundError(f"Missing file: {state_path}")
        states.append((state_path, load_json(state_path)))

    updated = 0
    for idx in range(len(states) - 1):
        current_path, current_state = states[idx]
        _, next_state = states[idx + 1]

        current_state["command_joint"] = next_state["robot_joint"]
        current_state["command_gripper"] = next_state["robot_gripper"]

        if not dry_run:
            dump_json(current_path, current_state)
        updated += 1

    return len(frame_dirs), updated


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "For each episode, set each frame's command_joint and command_gripper "
            "to the next frame's robot_joint and robot_gripper. The last frame is unchanged."
        )
    )
    parser.add_argument(
        "--episodes-dir",
        default="/root/autodl-tmp/water/episodes",
        help="Root directory containing episode_* folders.",
    )
    parser.add_argument(
        "--episode",
        action="append",
        help="Optional episode folder name to process, e.g. episode_000050. Can be passed multiple times.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be processed without modifying files.",
    )
    args = parser.parse_args()

    episodes_dir = Path(args.episodes_dir)
    if not episodes_dir.exists():
        raise FileNotFoundError(f"Episodes directory does not exist: {episodes_dir}")

    if args.episode:
        episode_dirs = [episodes_dir / name for name in args.episode]
    else:
        episode_dirs = sorted(
            p for p in episodes_dir.iterdir() if p.is_dir() and p.name.startswith("episode_")
        )

    processed_episodes = 0
    total_frames = 0
    total_updated = 0

    for episode_dir in episode_dirs:
        if not episode_dir.exists():
            raise FileNotFoundError(f"Episode directory does not exist: {episode_dir}")
        frame_count, updated_count = update_episode(episode_dir, dry_run=args.dry_run)
        processed_episodes += 1
        total_frames += frame_count
        total_updated += updated_count
        print(
            f"{episode_dir.name}: frames={frame_count}, updated={updated_count}, "
            f"last_frame_unchanged=yes"
        )

    print(
        f"done: episodes={processed_episodes}, frames={total_frames}, "
        f"updated_frames={total_updated}, dry_run={args.dry_run}"
    )


if __name__ == "__main__":
    main()
