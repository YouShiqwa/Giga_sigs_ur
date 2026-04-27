data_paths = [
    '/root/autodl-tmp/giga_hand/lerobot_delay_1',
]

data_or_config = []
for data_path in data_paths:
    data_or_config.append(
        dict(
            _class_name='LeRobotDataset',
            data_path=data_path,
            delta_info=dict(
                action=50,
            ),
            meta_name='meta',
        )
    )

config = dict(
    runners=['pi0.Pi0Trainer'],
    project_dir='./experiments/vla/pi0/sigs_local_giga_hand_delay_1',
    launch=dict(
        gpu_ids=[0],
        distributed_type='FSDP',
        fsdp_config=dict(
            fsdp_version='2',
            fsdp_auto_wrap_policy='TRANSFORMER_BASED_WRAP',
            fsdp_transformer_layer_cls_to_wrap='SiglipEncoderLayer,GemmaDecoderLayerWithExpert',
            fsdp_cpu_ram_efficient_loading='false',
            fsdp_state_dict_type='FULL_STATE_DICT',
        ),
    ),
    dataloaders=dict(
        train=dict(
            data_or_config=data_or_config,
            batch_size_per_gpu=16,
            num_workers=16,
            transform=dict(
                type='Pi0SIGSTransform',
                use_delta_joint_actions=True,
                delta_mask=[True, True, True, True, True, True, False],
                norm_stats_path='/root/autodl-tmp/giga_hand/lerobot_delay_1/meta/sigs_pi0_norm_stats.json',
                image_cfg=dict(
                    resize_imgs_with_padding=[224, 224],
                    enable_image_aug=True,
                    present_img_keys=[
                        'observation.images.cam_high',
                        'observation.images.cam_left_wrist',
                    ],
                ),
                prompt_cfg=dict(
                    tokenizer_model_path='/root/autodl-tmp/paligemma-3b-pt-224',
                    max_length=48,
                ),
                action_dim=32,
            ),
            sampler=dict(
                type='DefaultSampler',
                shuffle=True,
            ),
        ),
    ),
    models=dict(
        pretrained='/root/autodl-tmp/torch_pi0_base',
    ),
    optimizers=dict(
        type='AdamW',
        betas=(0.9, 0.95),
        lr=2.5e-5,
        eps=1e-8,
        weight_decay=1e-10,
    ),
    schedulers=dict(
        type='WarmupCosineScheduler',
        warmup_steps=1000,
        decay_steps=30000,
        end_value=0.1,
    ),
    train=dict(
        resume=False,
        max_steps=50000,
        gradient_accumulation_steps=1,
        mixed_precision='no',
        checkpoint_interval=10000,
        checkpoint_total_limit=3,
        checkpoint_keeps=[30000, 40000, 50000],
        checkpoint_safe_serialization=False,
        checkpoint_strict=False,
        log_with='tensorboard',
        log_interval=1,
        with_ema=True,
        dynamo_config=dict(backend='inductor'),
        activation_checkpointing=True,
        activation_class_names=[
            'SiglipEncoderLayer__##__16',
        ],
    ),
)
