"""Convert the sample AgiBot raw dataset into LeRobot v2.1 format.

This script is intentionally a little defensive because raw AgiBot releases can
vary in how they name the proprio/state/action datasets inside
``proprio_stats.h5``. The script supports two workflows:

1. Inspect one raw episode and print all HDF5 dataset keys:

   python scripts/convert_agibot_raw_to_lerobot.py \
     --raw-root /path/to/sample_dataset/sample_dataset \
     --print-h5-keys-only

2. Convert after confirming the state/action keys:

   python scripts/convert_agibot_raw_to_lerobot.py \
     --raw-root /path/to/sample_dataset/sample_dataset \
     --out-dir /path/to/lerobot_dataset \
     --state-key joint_position \
     --action-key action

If ``--state-key`` or ``--action-key`` is omitted, the script will try to guess
them from common names. When that guess is ambiguous, it raises an error and
prints the available keys.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import psutil
import torch
import tqdm
import tyro
from giga_datasets.datasets.lerobot_dataset import FastLeRobotDataset


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def get_cpu_memory(unit: str = 'GB') -> str:
    factors = {
        'GB': 1024 * 1024 * 1024,
        'MB': 1024 * 1024,
        'KB': 1024,
        'B': 1,
    }
    factor = factors[unit]
    mem_info = psutil.virtual_memory()
    mem_total = mem_info.total / factor
    mem_used = mem_info.used / factor
    return f'{mem_used:.2f}/{mem_total:.2f} {unit}'


def read_task_infos(task_info_dir: Path) -> dict[tuple[int, int], dict[str, Any]]:
    episode_info: dict[tuple[int, int], dict[str, Any]] = {}
    for json_path in sorted(task_info_dir.glob('task_*.json')):
        task_id = int(json_path.stem.split('_')[-1])
        records = json.loads(json_path.read_text())
        for record in records:
            episode_id = int(record['episode_id'])
            episode_info[(task_id, episode_id)] = record
    return episode_info


def visit_h5_datasets(h5_file: h5py.File) -> dict[str, tuple[tuple[int, ...], str]]:
    datasets: dict[str, tuple[tuple[int, ...], str]] = {}

    def _visit(name: str, obj: h5py.Dataset | h5py.Group) -> None:
        if isinstance(obj, h5py.Dataset):
            datasets[name] = (obj.shape, str(obj.dtype))

    h5_file.visititems(_visit)
    return datasets


def print_h5_keys(raw_root: Path) -> None:
    h5_paths = sorted(raw_root.glob('proprio_stats/*/*/proprio_stats.h5'))
    if not h5_paths:
        raise FileNotFoundError(f'No proprio_stats.h5 found under {raw_root}')

    sample_path = h5_paths[0]
    print(f'Sample HDF5: {sample_path}')
    with h5py.File(sample_path, 'r') as h5_file:
        for name, (shape, dtype) in visit_h5_datasets(h5_file).items():
            print(f'{name}: shape={shape}, dtype={dtype}')


def flatten_name(name: str) -> str:
    return name.lower().replace('/', '_')


def choose_dataset_key(
    h5_file: h5py.File,
    explicit_key: str | None,
    candidate_keywords: list[str],
    friendly_name: str,
) -> str:
    if explicit_key is not None:
        if explicit_key in h5_file:
            return explicit_key
        if explicit_key in visit_h5_datasets(h5_file):
            return explicit_key
        raise KeyError(f'{friendly_name} key "{explicit_key}" not found in HDF5.')

    dataset_map = visit_h5_datasets(h5_file)
    matches: list[str] = []
    for name, (shape, _) in dataset_map.items():
        if len(shape) == 0:
            continue
        lowered = flatten_name(name)
        if any(keyword in lowered for keyword in candidate_keywords):
            matches.append(name)

    if len(matches) == 1:
        return matches[0]

    msg = [
        f'Unable to infer {friendly_name} key automatically.',
        f'Candidate matches: {matches if matches else "none"}',
        'Available HDF5 datasets:',
    ]
    for name, (shape, dtype) in dataset_map.items():
        msg.append(f'  - {name}: shape={shape}, dtype={dtype}')
    raise ValueError('\n'.join(msg))


def build_prompt(record: dict[str, Any], prompt_mode: str) -> str:
    task_name = str(record.get('task_name', '')).strip()
    init_scene_text = str(record.get('init_scene_text', '')).strip()

    if prompt_mode == 'task_name':
        return task_name
    if prompt_mode == 'scene':
        return init_scene_text or task_name
    if prompt_mode == 'scene_plus_task':
        if init_scene_text:
            return f'{task_name}. {init_scene_text}'
        return task_name
    raise ValueError(f'Unknown prompt_mode: {prompt_mode}')


def read_video_frames(video_path: Path) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Failed to open video: {video_path}')

    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f'No frames decoded from video: {video_path}')
    return np.stack(frames, axis=0)


def infer_episode_lengths(
    state: np.ndarray,
    action: np.ndarray,
    videos: dict[str, np.ndarray],
) -> int:
    lengths = [state.shape[0], action.shape[0]]
    lengths.extend(video.shape[0] for video in videos.values())
    return min(lengths)


def create_empty_dataset(
    out_dir: Path,
    repo_id: str,
    robot_type: str,
    state_dim: int,
    action_dim: int,
    image_hw: tuple[int, int],
    mode: Literal['video', 'image'] = 'image',
    *,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> FastLeRobotDataset:
    height, width = image_hw

    state_names = [f'state_{i}' for i in range(state_dim)]
    action_names = [f'action_{i}' for i in range(action_dim)]
    camera_names = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']

    features: dict[str, Any] = {
        'observation.state': {
            'dtype': 'float32',
            'shape': (state_dim,),
            'names': state_names,
        },
        'action': {
            'dtype': 'float32',
            'shape': (action_dim,),
            'names': action_names,
        },
    }

    for cam in camera_names:
        features[f'observation.images.{cam}'] = {
            'dtype': mode,
            'shape': (3, height, width),
            'names': ['channels', 'height', 'width'],
        }

    return FastLeRobotDataset.create(
        root=out_dir,
        repo_id=repo_id,
        fps=30,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def convert_agibot_raw_to_lerobot(
    raw_root: Path,
    out_dir: Path | None = None,
    repo_id: str = 'giga-brain/agibot_sample',
    robot_type: str = 'agibot_g1',
    state_key: str | None = None,
    action_key: str | None = None,
    prompt_mode: Literal['task_name', 'scene', 'scene_plus_task'] = 'task_name',
    episode_limit: int | None = None,
    print_h5_keys_only: bool = False,
) -> None:
    raw_root = raw_root.resolve()
    if print_h5_keys_only:
        print_h5_keys(raw_root)
        return

    if out_dir is None:
        raise ValueError('--out-dir is required unless --print-h5-keys-only is used.')

    episode_records = read_task_infos(raw_root / 'task_info')
    if not episode_records:
        raise FileNotFoundError(f'No task_info json found under {raw_root / "task_info"}')

    episode_dirs = sorted(raw_root.glob('proprio_stats/*/*'))
    if episode_limit is not None:
        episode_dirs = episode_dirs[:episode_limit]

    if not episode_dirs:
        raise FileNotFoundError(f'No episode directories found under {raw_root / "proprio_stats"}')

    sample_episode_dir = episode_dirs[0]
    task_id = int(sample_episode_dir.parent.name)
    episode_id = int(sample_episode_dir.name)
    sample_h5 = sample_episode_dir / 'proprio_stats.h5'
    with h5py.File(sample_h5, 'r') as h5_file:
        resolved_state_key = choose_dataset_key(
            h5_file,
            state_key,
            candidate_keywords=['qpos', 'joint', 'state', 'proprio', 'position'],
            friendly_name='state',
        )
        resolved_action_key = choose_dataset_key(
            h5_file,
            action_key,
            candidate_keywords=['action', 'control', 'target', 'command'],
            friendly_name='action',
        )
        state = np.asarray(h5_file[resolved_state_key])
        action = np.asarray(h5_file[resolved_action_key])

    sample_obs_dir = raw_root / 'observations' / str(task_id) / str(episode_id) / 'videos'
    camera_map = {
        'observation.images.cam_high': sample_obs_dir / 'head_color.mp4',
        'observation.images.cam_left_wrist': sample_obs_dir / 'hand_left_color.mp4',
        'observation.images.cam_right_wrist': sample_obs_dir / 'hand_right_color.mp4',
    }
    sample_videos = {key: read_video_frames(path) for key, path in camera_map.items()}
    image_hw = sample_videos['observation.images.cam_high'].shape[1:3]

    dataset = create_empty_dataset(
        out_dir=out_dir.resolve(),
        repo_id=repo_id,
        robot_type=robot_type,
        state_dim=int(state.shape[-1]),
        action_dim=int(action.shape[-1]),
        image_hw=(int(image_hw[0]), int(image_hw[1])),
        mode='video',
    )

    print(f'Using state_key={resolved_state_key}')
    print(f'Using action_key={resolved_action_key}')
    print(f'Writing LeRobot dataset to {out_dir}')

    for episode_dir in tqdm.tqdm(episode_dirs, desc='Episodes'):
        task_id = int(episode_dir.parent.name)
        episode_id = int(episode_dir.name)
        record = episode_records.get((task_id, episode_id))
        if record is None:
            print(f'Skip task_id={task_id} episode_id={episode_id}: missing task_info record')
            continue

        proprio_path = episode_dir / 'proprio_stats.h5'
        obs_dir = raw_root / 'observations' / str(task_id) / str(episode_id) / 'videos'
        camera_paths = {
            'observation.images.cam_high': obs_dir / 'head_color.mp4',
            'observation.images.cam_left_wrist': obs_dir / 'hand_left_color.mp4',
            'observation.images.cam_right_wrist': obs_dir / 'hand_right_color.mp4',
        }

        missing_camera_paths = [path for path in camera_paths.values() if not path.exists()]
        if missing_camera_paths:
            print(f'Skip task_id={task_id} episode_id={episode_id}: missing camera files {missing_camera_paths}')
            continue

        try:
            with h5py.File(proprio_path, 'r') as h5_file:
                state = np.asarray(h5_file[resolved_state_key], dtype=np.float32)
                action = np.asarray(h5_file[resolved_action_key], dtype=np.float32)

            videos = {key: read_video_frames(path) for key, path in camera_paths.items()}
            length = infer_episode_lengths(state, action, videos)
            task_prompt = build_prompt(record, prompt_mode=prompt_mode)

            for idx in range(length):
                frame = {
                    'observation.state': torch.from_numpy(state[idx]),
                    'action': torch.from_numpy(action[idx]),
                }
                for key, video in videos.items():
                    frame[key] = video[idx]
                dataset.add_frame(frame, task_prompt)

            dataset.save_episode()
            print(
                f'Converted task_id={task_id} episode_id={episode_id} '
                f'frames={length} memory={get_cpu_memory()}'
            )
        except Exception as exc:  # noqa: BLE001
            print(f'Failed task_id={task_id} episode_id={episode_id}: {exc}')


if __name__ == '__main__':
    tyro.cli(convert_agibot_raw_to_lerobot)
