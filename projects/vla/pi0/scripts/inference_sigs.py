import json
import os

import numpy as np
import torch
import tyro
from giga_datasets import load_dataset

from giga_models.pipelines.vla.pi0.pipeline_pi0_sigs import Pi0SIGSPipeline


def inference(
    model_path: str,
    data_path: str,
    norm_stats_path: str,
    tokenizer_model_path: str = '/root/autodl-tmp/paligemma-3b-pt-224',
    vis_output_path: str | None = None,
    device: str = 'cuda',
    action_chunk: int = 50,
    original_action_dim: int = 7,
    present_img_keys: list[str] | None = None,
    delta_mask: list[bool] | None = None,
):
    """Run inference with a SIGS-style Pi0 model on a custom LeRobot dataset."""
    torch.cuda.set_device(device)
    if vis_output_path is not None:
        os.makedirs(vis_output_path, exist_ok=True)

    if present_img_keys is None:
        present_img_keys = [
            'observation.images.cam_high',
            'observation.images.cam_left_wrist',
        ]

    with open(norm_stats_path, 'r') as f:
        norm_stats_data = json.load(f)['norm_stats']

    pipe = Pi0SIGSPipeline(
        model_path=model_path,
        tokenizer_model_path=tokenizer_model_path,
        state_norm_stats=norm_stats_data['observation.state'],
        action_norm_stats=norm_stats_data['action'],
        original_action_dim=original_action_dim,
        present_img_keys=present_img_keys,
        delta_mask=delta_mask,
    )
    pipe.to(device)
    pipe.compile(fullgraph=True)

    data_or_config = [
        dict(
            _class_name='LeRobotDataset',
            data_path=data_path,
            delta_info=dict(
                action=action_chunk,
            ),
            meta_name='meta',
        )
    ]
    dataset = load_dataset(data_or_config)

    for idx in range(0, 1000, 100):
        if idx >= len(dataset):
            break
        data = dataset[idx]
        images = {key: data[key] for key in present_img_keys}
        task = data['task']
        state = data['observation.state']

        pred_action = pipe(images, task, state)

        if vis_output_path is not None:
            action_names = None
            if 'meta' in data:
                action_names = data['meta'].info['features']['action']['names']
            visualize_result(
                data['action'].numpy(),
                pred_action.numpy(),
                os.path.join(vis_output_path, f'{idx}.png'),
                action_names,
            )


def visualize_result(gt_action: np.ndarray, pred_action: np.ndarray, out_path: str, action_names: list[str] | None = None):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    num_ts, num_dim = gt_action.shape
    fig, axs = plt.subplots(num_dim, 1, figsize=(10, 2 * num_dim))

    time_axis = np.arange(num_ts) / 30.0
    colors = plt.cm.viridis(np.linspace(0, 1, num_dim))

    if action_names is None or len(action_names) == 0:
        action_names = [str(i) for i in range(num_dim)]

    if num_dim == 1:
        axs = [axs]

    for ax_idx in range(num_dim):
        ax = axs[ax_idx]
        ax.plot(time_axis, gt_action[:, ax_idx], label='GT', color=colors[ax_idx], linewidth=2, linestyle='-')
        ax.plot(time_axis, pred_action[:, ax_idx], label='Pred', color=colors[ax_idx], linewidth=2, linestyle='--')
        ax.set_title(f'Joint {ax_idx}: {action_names[ax_idx]}')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Position')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    tyro.cli(inference)
