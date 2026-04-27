#!/usr/bin/env python3
"""Compute Pi0-style normalization stats for the fruit LeRobot dataset.

This version is adapted for the custom single-arm fruit dataset:
- observation.state: 7 dims = 6 joints + 1 gripper
- action: 7 dims = 6 command joints + 1 command gripper

Unlike the stock Pi0 script, this file:
- does not apply AlohaInputs(adapt_to_pi=True)
- supports a custom delta mask for your action dimensions
- pads state/action to the requested action_dim before computing stats
"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import numpydantic
import pydantic
import torch
import tyro
from giga_datasets import load_dataset
from giga_models.pipelines.vla.pi0.pi0_utils import PadStatesAndActions
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from tqdm import tqdm


@pydantic.dataclasses.dataclass
class NormStats:
    mean: numpydantic.NDArray
    std: numpydantic.NDArray
    q01: numpydantic.NDArray | None = None
    q99: numpydantic.NDArray | None = None


class RunningStats:
    def __init__(self):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None
        self._histograms = None
        self._bin_edges = None
        self._num_quantile_bins = 5000

    def update(self, batch: np.ndarray) -> None:
        if batch.ndim == 1:
            batch = batch.reshape(-1, 1)
        num_elements, vector_length = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [np.zeros(self._num_quantile_bins) for _ in range(vector_length)]
            self._bin_edges = [np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._num_quantile_bins + 1) for i in range(vector_length)]
        else:
            if vector_length != self._mean.size:
                raise ValueError("The length of new vectors does not match the initialized vector length.")
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)
            if max_changed or min_changed:
                self._adjust_histograms()

        self._count += num_elements
        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (num_elements / self._count)
        self._update_histograms(batch)

    def get_statistics(self) -> NormStats:
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")
        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(mean=self._mean, std=stddev, q01=q01, q99=q99)

    def _adjust_histograms(self) -> None:
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            new_edges = np.linspace(self._min[i], self._max[i], self._num_quantile_bins + 1)
            new_hist, _ = np.histogram(old_edges[:-1], bins=new_edges, weights=self._histograms[i])
            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        for i in range(batch.shape[1]):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles: list[float]) -> list[np.ndarray]:
        results = []
        for q in quantiles:
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, target_count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results


class _NormStatsDict(pydantic.BaseModel):
    norm_stats: dict[str, NormStats]


class FruitDeltaActions:
    """Convert absolute actions to delta actions with a custom mask."""

    def __init__(self, mask: list[bool]) -> None:
        self.mask = torch.tensor(mask, dtype=torch.bool)

    def to(self, device: torch.device | str) -> None:
        self.mask = self.mask.to(device)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if "action" not in data or "observation.state" not in data:
            return data

        state = data["observation.state"]
        action = data["action"]
        dims = self.mask.shape[-1]

        if state.shape[-1] < dims or action.shape[-1] < dims:
            raise ValueError(
                f"delta mask length {dims} exceeds state/action dims: "
                f"state={state.shape[-1]}, action={action.shape[-1]}"
            )

        action = action.clone()
        action[..., :dims] -= torch.where(
            self.mask,
            state[..., :dims],
            torch.zeros_like(state[..., :dims]),
        ).unsqueeze(-2)
        data["action"] = action
        return data


class TransformDataset(Dataset):
    def __init__(self, dataset, data_transforms, return_keys):
        self.dataset = dataset
        self.data_transforms = data_transforms
        self.return_keys = return_keys

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        for transform in self.data_transforms:
            data = transform(data)

        result = {}
        for key in self.return_keys:
            values = np.asarray(data[key], dtype=np.float64)
            result[key] = values.reshape(-1, values.shape[-1])
        return result


def serialize_json(norm_stats: dict[str, NormStats]) -> str:
    return _NormStatsDict(norm_stats=norm_stats).model_dump_json(indent=2)


def compute_norm_stats(
    data_paths: list[str],
    output_path: str,
    sample_rate: float = 1.0,
    action_chunk: int = 50,
    action_dim: int = 32,
    delta_mask: list[bool] = [True, True, True, True, True, True, False],
    num_workers: int = 16,
) -> None:
    """Compute normalization stats for the custom fruit LeRobot dataset."""
    output_path = pathlib.Path(output_path)

    data_or_config = [
        dict(
            _class_name="LeRobotDataset",
            data_path=data_path,
            delta_info=dict(action=action_chunk),
            meta_name="meta",
            skip_video_decoding=True,
        )
        for data_path in data_paths
    ]
    dataset = load_dataset(data_or_config)

    keys = ["observation.state", "action"]
    stats = {key: RunningStats() for key in keys}

    data_transforms = [
        FruitDeltaActions(mask=delta_mask),
        PadStatesAndActions(action_dim=action_dim),
    ]

    num_frames = int(sample_rate * len(dataset))
    shuffle = sample_rate < 1.0

    transform_dataset = TransformDataset(dataset, data_transforms, keys)
    dataloader = DataLoader(
        transform_dataset,
        batch_size=1,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )

    for batch_idx, batch_data in tqdm(enumerate(dataloader), total=num_frames, desc="Computing norm stats"):
        if batch_idx >= num_frames:
            break
        for key in keys:
            stats[key].update(batch_data[key][0].numpy())

    norm_stats = {key: value.get_statistics() for key, value in stats.items()}

    print(f"Writing stats to: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialize_json(norm_stats))


if __name__ == "__main__":
    tyro.cli(compute_norm_stats)
