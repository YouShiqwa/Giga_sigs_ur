import torch

from ....models import PI0Policy
from ...pipeline import BasePipeline
from .pi0_utils import ImageTransform, Normalize, PadStatesAndActions, PromptTokenizerTransform, Unnormalize


class SIGSAbsoluteActions:
    """Convert delta actions back to absolute actions for custom single-arm robots."""

    def __init__(self, mask: list[bool] | None = None, original_action_dim: int = 7) -> None:
        if mask is None:
            mask = [True, True, True, True, True, True, False]
        self.mask = torch.tensor(mask, dtype=torch.bool)
        self.original_action_dim = original_action_dim

    def to(self, device: torch.device | str) -> None:
        self.mask = self.mask.to(device)

    def __call__(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if 'action' not in data or 'observation.state' not in data:
            return data

        action = data['action']
        state = data['observation.state']
        dims = min(self.mask.shape[-1], self.original_action_dim, state.shape[-1], action.shape[-1])

        restored_action = action.clone()
        restored_action[..., :dims] += torch.where(
            self.mask[:dims],
            state[..., :dims],
            torch.zeros_like(state[..., :dims]),
        ).unsqueeze(-2)
        data['action'] = restored_action[..., : self.original_action_dim]
        return data


class Pi0SIGSPipeline(BasePipeline):
    """Inference pipeline for custom SIGS-style Pi0 fine-tuning."""

    def __init__(
        self,
        model_path: str,
        tokenizer_model_path: str,
        state_norm_stats: dict,
        action_norm_stats: dict,
        original_action_dim: int = 7,
        present_img_keys: list[str] | None = None,
        resize_imgs_with_padding: tuple[int, int] = (224, 224),
        delta_mask: list[bool] | None = None,
        use_quantiles: bool = False,
    ) -> None:
        super().__init__()
        self.policy = PI0Policy.from_pretrained(model_path)
        self.policy.eval()
        self.device = 'cpu'
        self.original_action_dim = original_action_dim

        self.state_normalize_transform = Normalize(state_norm_stats, use_quantiles=use_quantiles)
        self.action_unnormalize_transform = Unnormalize(action_norm_stats, use_quantiles=use_quantiles)
        self.pad_states_and_actions_transform = PadStatesAndActions(action_dim=32)
        self.image_transform = ImageTransform(
            resize_imgs_with_padding=resize_imgs_with_padding,
            present_img_keys=present_img_keys,
            enable_image_aug=False,
        )
        self.prompt_tokenizer_transform = PromptTokenizerTransform(
            tokenizer_model_path=tokenizer_model_path,
            max_length=48,
        )
        self.absolute_actions_transform = SIGSAbsoluteActions(mask=delta_mask, original_action_dim=original_action_dim)

    def to(self, device: torch.device | str):
        self.device = device
        self.policy.to(device)
        self.state_normalize_transform.to(device)
        self.action_unnormalize_transform.to(device)
        self.absolute_actions_transform.to(device)
        return self

    def compile(self, **kwargs) -> None:
        self.policy.sample_actions = torch.compile(self.policy.sample_actions, **kwargs)

    @torch.no_grad()
    def __call__(
        self,
        images: dict[str, torch.Tensor],
        task: str,
        state: torch.Tensor,
    ) -> torch.Tensor:
        original_device = state.device
        raw_state = state.to(self.device)
        images = {key: value.to(self.device) for key, value in images.items()}

        normalized_state = self.state_normalize_transform(raw_state)
        processed_images, img_masks = self.image_transform(images)
        lang_tokens, lang_masks = self.prompt_tokenizer_transform({'task': task, 'observation.state': normalized_state})
        padded_state = self.pad_states_and_actions_transform({'observation.state': normalized_state})['observation.state']

        padded_state = padded_state[None, ...]
        for idx in range(len(processed_images)):
            processed_images[idx] = processed_images[idx][None, ...]
            img_masks[idx] = img_masks[idx][None, ...]
        lang_tokens = lang_tokens[None, ...]
        lang_masks = lang_masks[None, ...]

        pred_action = self.policy.sample_actions(processed_images, img_masks, lang_tokens, lang_masks, state=padded_state)

        output_dict = {
            'action': pred_action[0],
            'observation.state': self.pad_states_and_actions_transform({'observation.state': raw_state})['observation.state'],
        }
        output_dict['action'] = self.action_unnormalize_transform(output_dict['action'])
        output_dict = self.absolute_actions_transform(output_dict)
        return output_dict['action'].to(original_device)
