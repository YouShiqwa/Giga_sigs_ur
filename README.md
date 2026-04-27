# 转换raw数据
有两种方式可以考虑：一种是直接延迟一帧 当作action数据 第二种 是直接使用gello的数据试一试  
经过初步实验，直接延迟一帧的数据可以直接使用  

# pi0复现
使用giga框架复现
## 延迟state数据并转换为lerobot格式
注意修改路径以及task描述，这里的数据转换，可以与giga共用
```
python /root/autodl-tmp/task_2/script/convert.py
python /root/autodl-tmp/giga_hand/script/convert.py \
  --episodes-dir /root/autodl-tmp/giga_hand/clean/episodes \
  --out-dir /root/autodl-tmp/giga_hand/clean/episodes/lerobot_delay_1
```


## 计算pi0的归一化值
```
conda activate giga_pi0
cd /root/autodl-tmp/giga-models/projects/vla/pi0
python scripts/compute_norm_stats_pi0_sigs.py \
  --data-paths /root/autodl-tmp/data_fruit/lerobot_dalay_1 \
  --output-path /root/autodl-tmp/data_fruit/lerobot_dalay_1/meta/sigs_pi0_norm_stats.json \
  --sample-rate 1.0 \
  --action-chunk 50 \
  --action-dim 32 \
  --delta-mask True True True True True True False
```

### 修改缓存位置
HF的默认缓存路径在系统盘，修改到数据盘
```conda activate giga_pi0
cd /root/autodl-tmp/giga-models/projects/vla/pi0
mkdir -p /root/autodl-tmp/hf_cache/datasets
HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets \
python scripts/compute_norm_stats_pi0_sigs.py \
  --data-paths /root/autodl-tmp/giga_hand/lerobot_delay_1 \
  --output-path /root/autodl-tmp/giga_hand/lerobot_delay_1/meta/sigs_pi0_norm_stats.json \
  --sample-rate 1.0 \
  --action-chunk 50 \
  --action-dim 32 \
  --delta-mask True True True True True True False

```

## 训练pi0
cd /root/autodl-tmp/giga-models/projects/vla/pi0
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/train.py --config configs.pi0_sigs_local.config


### 修改缓存位置
```
cd /root/autodl-tmp/giga-models/projects/vla/pi0

mkdir -p /root/autodl-tmp/hf_cache/datasets
mkdir -p /root/autodl-tmp/hf_cache/hub
mkdir -p /root/autodl-tmp/tmp

export HF_HOME=/root/autodl-tmp/hf_cache
export HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets
export TRANSFORMERS_CACHE=/root/autodl-tmp/hf_cache/hub
export TMPDIR=/root/autodl-tmp/tmp

HF_HOME=/root/autodl-tmp/hf_cache \
HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets \
TRANSFORMERS_CACHE=/root/autodl-tmp/hf_cache/hub \
TMPDIR=/root/autodl-tmp/tmp \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py --config configs.pi0_sigs_local.config
```


## 可视化过程
```
conda activate giga_pi0
cd /root/autodl-tmp/giga-models/projects/vla/pi0
tensorboard --logdir ./experiments/vla/pi0/sigs_local --host 0.0.0.0 --port 6006
```
## 推理pi0


cd /root/autodl-tmp/giga-models/projects/vla/pi0
HF_HOME=/root/autodl-tmp/hf_cache \
HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets \
TRANSFORMERS_CACHE=/root/autodl-tmp/hf_cache/hub \
TMPDIR=/root/autodl-tmp/tmp \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/inference_sigs.py \
  --model-path /root/autodl-tmp/giga-models/projects/vla/pi0/experiments/vla/pi0/sigs_local_giga_hand_delay_1/models/checkpoint_epoch_40_step_50000/model_ema \
  --tokenizer-model-path /root/autodl-tmp/paligemma-3b-pt-224 \
  --data-path /root/autodl-tmp/data_hand/lerobot_delay_1 \
  --norm-stats-path /root/autodl-tmp/data_hand/lerobot_delay_1/meta/sigs_pi0_norm_stats.json \
  --vis-output-path /root/autodl-tmp/giga-models/projects/vla/pi0/experiments/vla/pi0/sigs_local_giga_hand_delay_1/models/checkpoint_epoch_32_step_50000/vis_50000 \
  --device cuda:0 \
  --action-chunk 50 \
  --original-action-dim 7






# 计算归一化数据giga
cd /root/autodl-tmp/giga-models/giga-brain-0
python scripts/compute_norm_stats.py \
  --data-paths /root/autodl-tmp/water/lerobot_delay_1 \
  --output-path /root/autodl-tmp/water/lerobot_delay_1/meta/giga_fruit_norm_stats.json \
  --embodiment-id 3 \
  --delta-mask True True True True True True False \
  --sample-rate 1.0 \
  --action-chunk 50 \
  --action-dim 32


更换缓存位置：
mkdir -p /root/autodl-tmp/hf_cache/datasets
HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets python scripts/compute_norm_stats.py \
  --data-paths /root/autodl-tmp/water/lerobot_delay_1 \
  --output-path /root/autodl-tmp/water/lerobot_delay_1/meta/giga_fruit_norm_stats.json \
  --embodiment-id 3 \
  --delta-mask True True True True True True False \
  --sample-rate 1.0 \
  --action-chunk 50 \
  --action-dim 32




## 训练giga

更改缓存位置
```
mkdir -p /root/autodl-tmp/hf_home/datasets
cd /root/autodl-tmp/giga-models/giga-brain-0
HF_HOME=/root/autodl-tmp/hf_home \
HF_DATASETS_CACHE=/root/autodl-tmp/hf_home/datasets \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py --config configs.giga_brain_0_fruit_finetune.config
```

cd /root/autodl-tmp/giga-models/giga-brain-0
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/train.py --config configs.giga_brain_0_fruit_finetune.config

##  可视化训练
conda activate giga_world_0
cd /root/autodl-tmp/giga-models/giga-brain-0
tensorboard \
  --logdir /root/autodl-tmp/giga-models/giga-brain-0/experiments/vla/giga_brain_0_water/finetune_local \
  --host 0.0.0.0 \
  --port 6006

## 推理giga


cd /root/autodl-tmp/giga-models/giga-brain-0

HF_HOME=/root/autodl-tmp/hf_cache \
HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets \
TRANSFORMERS_CACHE=/root/autodl-tmp/hf_cache/hub \
TMPDIR=/root/autodl-tmp/tmp \
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/inference_fruit.py \
  --model-path /root/autodl-tmp/exp_giga_hand_50000 \
  --tokenizer-model-path /root/autodl-tmp/paligemma-3b-pt-224 \
  --data-path /root/autodl-tmp/data_hand/lerobot_delay_1 \
  --norm-stats-path /root/autodl-tmp/data_hand/lerobot_delay_1/meta/sigs_pi0_norm_stats.json \
  --output-path /root/autodl-tmp/exp_giga_hand_50000/vis_50000 \
  --device cuda:0 \
  --action-chunk 50 \
  --original-action-dim 7






上传数据集  hf upload-large-folder YouShiqwa/SIGS_UR_Datasets   /root/autodl-tmp/data_fruit/lerobot_dalay_1     --repo-type dataset