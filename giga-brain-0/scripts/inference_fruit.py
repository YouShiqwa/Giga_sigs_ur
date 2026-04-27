import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import torch
import tyro

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from giga_datasets import load_dataset
from giga_models import GigaBrain0Pipeline


DEFAULT_MODEL_PATH = '/root/autodl-tmp/exp_giga_fruit/experiments/vla/giga_brain_0_fruit/finetune_local/models/checkpoint_epoch_72_step_28000'
DEFAULT_TOKENIZER_PATH = '/root/autodl-tmp/paligemma-3b-pt-224'
DEFAULT_DATA_PATH = '/root/autodl-tmp/task_2/lerobot_delay_1'
DEFAULT_NORM_STATS_PATH = '/root/autodl-tmp/exp_giga_fruit/experiments/vla/giga_brain_0_fruit/finetune_local/giga_fruit_norm_stats.json'
DEFAULT_OUTPUT_PATH = '/root/autodl-tmp/exp_giga_fruit/vis_28000'
DEFAULT_PRESENT_IMG_KEYS = [
    'observation.images.cam_high',
    'observation.images.cam_left_wrist',
]
DEFAULT_DELTA_MASK = [True, True, True, True, True, True, False]
DEFAULT_EMBODIMENT_ID = 3
DEFAULT_ACTION_CHUNK = 50
DEFAULT_ACTION_DIM = 7


def resolve_model_dir(model_path: str) -> str:
    path = Path(model_path)
    if (path / 'config.json').exists():
        return str(path)
    for candidate in ['model_ema', 'model']:
        candidate_path = path / candidate
        if (candidate_path / 'config.json').exists():
            return str(candidate_path)
    raise FileNotFoundError(f'Could not find a valid GigaBrain model directory under {model_path}')


def inference_giga_brain_0_fruit(
    model_path: str = DEFAULT_MODEL_PATH,
    data_path: str = DEFAULT_DATA_PATH,
    norm_stats_path: str = DEFAULT_NORM_STATS_PATH,
    output_path: str = DEFAULT_OUTPUT_PATH,
    tokenizer_model_path: str = DEFAULT_TOKENIZER_PATH,
    fast_tokenizer_path: str | None = None,
    device: str = 'cuda:0',
    action_chunk: int = DEFAULT_ACTION_CHUNK,
    original_action_dim: int = DEFAULT_ACTION_DIM,
    embodiment_id: int = DEFAULT_EMBODIMENT_ID,
    delta_mask: list[bool] = DEFAULT_DELTA_MASK,
    present_img_keys: list[str] = DEFAULT_PRESENT_IMG_KEYS,
    num_examples: int = 10,
    index_stride: int = 100,
):
    torch.cuda.set_device(device)
    os.makedirs(output_path, exist_ok=True)

    model_dir = resolve_model_dir(model_path)

    with open(norm_stats_path, 'r') as f:
        norm_stats_data = json.load(f)['norm_stats']

    pipe = GigaBrain0Pipeline(
        model_path=model_dir,
        tokenizer_model_path=tokenizer_model_path,
        fast_tokenizer_path=fast_tokenizer_path,
        embodiment_id=embodiment_id,
        state_norm_stats=norm_stats_data['observation.state'],
        action_norm_stats=norm_stats_data['action'],
        delta_mask=delta_mask,
        original_action_dim=original_action_dim,
        discrete_state_input=True,
        autoregressive_inference_mode=False,
        depth_img_prefix_name=None,
    )
    pipe.image_transform.present_img_keys = list(present_img_keys)
    pipe.to(device)
    pipe.compile()

    data_or_config = [
        dict(
            _class_name='LeRobotDataset',
            data_path=data_path,
            delta_info={
                'action': action_chunk,
            },
            meta_name='meta',
        )
    ]
    dataset = load_dataset(data_or_config)

    max_examples = min(num_examples, len(dataset))
    for example_idx in range(max_examples):
        idx = example_idx * index_stride
        if idx >= len(dataset):
            break
        data = dataset[idx]

        images = {key: data[key] for key in present_img_keys}
        task = data['task']
        state = data['observation.state']

        pred_action = pipe(images, task, state)

        action_names = None
        if 'meta' in data and 'names' in data['meta'].info['features']['action']:
            action_names = data['meta'].info['features']['action']['names']
        fps = data['meta'].info.get('fps', 30) if 'meta' in data else 30
        visualize_result(
            data['action'].numpy(),
            pred_action.numpy(),
            os.path.join(output_path, f'{idx}.png'),
            action_names,
            fps=fps,
            action_dim=original_action_dim,
        )



def visualize_result(
    gt_action: np.ndarray,
    pred_action: np.ndarray,
    out_path: str,
    action_names: list[str] | None = None,
    fps: int = 30,
    action_dim: int = DEFAULT_ACTION_DIM,
) -> None:
    pred_action = pred_action[:, :action_dim]
    gt_action = gt_action[:, :action_dim]

    num_ts, num_dim = gt_action.shape
    fig, axs = plt.subplots(num_dim, 1, figsize=(10, 2 * num_dim))
    if num_dim == 1:
        axs = [axs]

    time_axis = np.arange(num_ts) / float(fps)
    colors = plt.cm.viridis(np.linspace(0, 1, num_dim))

    if action_names is None or len(action_names) == 0:
        action_names = [str(i) for i in range(num_dim)]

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
    tyro.cli(inference_giga_brain_0_fruit)
