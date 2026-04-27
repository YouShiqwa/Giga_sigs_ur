#!/usr/bin/env python3
"""Convert frame-organized fruit episodes to LeRobot v2.1 format.

Input layout example:
  episodes/
    episode_000000/
      frame_000000/
        camera_0.png
        camera_1.png
        robot_state.json

Mapping:
  camera_0.png -> observation.images.cam_left_wrist
  camera_1.png -> observation.images.cam_high
  robot_joint + robot_gripper -> observation.state
  command_joint + command_gripper -> action
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import tqdm
from giga_datasets.datasets.lerobot_dataset import FastLeRobotDataset
from PIL import Image


def get_cpu_memory(unit: str = "GB") -> str:
    factors = {
        "GB": 1024 * 1024 * 1024,
        "MB": 1024 * 1024,
        "KB": 1024,
        "B": 1,
    }
    factor = factors[unit]
    mem_info = psutil.virtual_memory()
    return f"{mem_info.used / factor:.2f}/{mem_info.total / factor:.2f} {unit}"


def natural_episode_dirs(episodes_dir: Path) -> list[Path]:
    return sorted(
        [p for p in episodes_dir.iterdir() if p.is_dir() and p.name.startswith("episode_")],
        key=lambda p: int(p.name.split("_")[-1]),
    )


def natural_frame_dirs(episode_dir: Path) -> list[Path]:
    return sorted(
        [p for p in episode_dir.iterdir() if p.is_dir() and p.name.startswith("frame_")],
        key=lambda p: int(p.name.split("_")[-1]),
    )


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_frame(frame_dir: Path) -> dict[str, Any]:
    camera_0 = frame_dir / "camera_0.png"
    camera_1 = frame_dir / "camera_1.png"
    state_path = frame_dir / "robot_state.json"

    missing = [str(p) for p in [camera_0, camera_1, state_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing files in {frame_dir}: {missing}")

    state_data = json.loads(state_path.read_text(encoding="utf-8"))

    robot_joint = state_data["robot_joint"]
    robot_gripper = state_data["robot_gripper"]
    command_joint = state_data["command_joint"]
    command_gripper = state_data["command_gripper"]

    observation_state = np.asarray(list(robot_joint) + [robot_gripper], dtype=np.float32)
    action = np.asarray(list(command_joint) + [command_gripper], dtype=np.float32)

    return {
        "observation.state": torch.from_numpy(observation_state),
        "action": torch.from_numpy(action),
        "observation.images.cam_left_wrist": load_image(camera_0),
        "observation.images.cam_high": load_image(camera_1),
    }


def infer_feature_spec(episodes_dir: Path) -> tuple[int, int, tuple[int, int]]:
    for episode_dir in natural_episode_dirs(episodes_dir):
        for frame_dir in natural_frame_dirs(episode_dir):
            frame = load_frame(frame_dir)
            state_dim = int(frame["observation.state"].shape[0])
            action_dim = int(frame["action"].shape[0])
            height, width = frame["observation.images.cam_high"].shape[:2]
            return state_dim, action_dim, (height, width)
    raise FileNotFoundError(f"No valid frames found under {episodes_dir}")


def create_empty_dataset(
    out_dir: Path,
    repo_id: str,
    robot_type: str,
    fps: int,
    state_dim: int,
    action_dim: int,
    image_hw: tuple[int, int],
    use_videos: bool,
) -> FastLeRobotDataset:
    height, width = image_hw

    state_names = [f"joint_{i}" for i in range(state_dim - 1)] + ["gripper"]
    action_names = [f"joint_{i}" for i in range(action_dim - 1)] + ["gripper"]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": action_names,
        },
        "observation.images.cam_high": {
            "dtype": "video" if use_videos else "image",
            "shape": (3, height, width),
            "names": ["channels", "height", "width"],
        },
        "observation.images.cam_left_wrist": {
            "dtype": "video" if use_videos else "image",
            "shape": (3, height, width),
            "names": ["channels", "height", "width"],
        },
    }

    return FastLeRobotDataset.create(
        root=out_dir,
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=use_videos,
        tolerance_s=0.0001,
        image_writer_processes=10,
        image_writer_threads=5,
        video_backend=None,
    )


def convert_episodes(
    episodes_dir: Path,
    out_dir: Path,
    task: str,
    repo_id: str,
    robot_type: str,
    fps: int,
    use_videos: bool,
    episode_limit: int | None,
) -> None:
    state_dim, action_dim, image_hw = infer_feature_spec(episodes_dir)
    dataset = create_empty_dataset(
        out_dir=out_dir,
        repo_id=repo_id,
        robot_type=robot_type,
        fps=fps,
        state_dim=state_dim,
        action_dim=action_dim,
        image_hw=image_hw,
        use_videos=use_videos,
    )

    episode_dirs = natural_episode_dirs(episodes_dir)
    if episode_limit is not None:
        episode_dirs = episode_dirs[:episode_limit]

    print(f"episodes_dir={episodes_dir}")
    print(f"out_dir={out_dir}")
    print(f"task={task}")
    print(f"state_dim={state_dim}, action_dim={action_dim}, image_hw={image_hw}, fps={fps}")
    print("image mapping: camera_1 -> cam_high, camera_0 -> cam_left_wrist")

    for episode_dir in tqdm.tqdm(episode_dirs, desc="Episodes"):
        frame_dirs = natural_frame_dirs(episode_dir)
        if not frame_dirs:
            print(f"skip {episode_dir.name}: no frame directories found")
            continue

        try:
            for frame_dir in frame_dirs:
                frame = load_frame(frame_dir)
                dataset.add_frame(frame, task)
            dataset.save_episode()
            print(f"{episode_dir.name} done, frames={len(frame_dirs)}, cpu_mem={get_cpu_memory()}")
        except Exception as exc:
            print(f"{episode_dir.name} error: {exc}")
            continue


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert delay_1 fruit episodes to LeRobot format.")
    parser.add_argument(
        "--episodes-dir",
        default="/root/autodl-tmp/water/episodes",
        help="Directory containing episode_* folders.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for the LeRobot dataset.",
    )
    parser.add_argument(
        "--task",
        default="Pour the water from the cup into the bowl.",
        help="Task prompt stored for every frame.",
    )
    parser.add_argument(
        "--repo-id",
        default="water/delay_1_lerobot",
        help="LeRobot repo_id metadata.",
    )
    parser.add_argument( #沿用第一次的称呼 在giga中配置好
        "--robot-type",
        default="fruit_robot",
        help="LeRobot robot_type metadata.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Dataset FPS.",
    )
    parser.add_argument(
        "--use-videos",
        action="store_true",
        help="Store image streams as videos instead of individual images.",
    )
    parser.add_argument(
        "--episode-limit",
        type=int,
        default=None,
        help="Optional number of episodes to convert for debugging.",
    )
    args = parser.parse_args()

    convert_episodes(
        episodes_dir=Path(args.episodes_dir).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        task=args.task,
        repo_id=args.repo_id,
        robot_type=args.robot_type,
        fps=args.fps,
        use_videos=args.use_videos,
        episode_limit=args.episode_limit,
    )


if __name__ == "__main__":
    main()
