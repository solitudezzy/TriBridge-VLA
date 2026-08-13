# TriBridge-VLA

TriBridge-VLA is a lightweight Vision-Language-Action framework for resource-constrained robotic manipulation. The model uses a compact Qwen2.5-0.5B vision-language backbone together with dual-view visual input, proprioceptive state, ActionQuery-based multimodal aggregation, and a multi-source Bridge Attention policy to map vision-language representations into continuous action chunks. The project supports LoRA-based efficient fine-tuning and LIBERO simulation evaluation, with the goal of reducing training memory, inference cost, and deployment overhead while maintaining strong manipulation performance.

## Quick Start

```bash
# Environment
export MUJOCO_GL=egl
export PYTHONPATH=$PYTHONPATH:/path/to/LIBERO
```

```bash
# Train
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vlm_path pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b \
  --data_root_dir data/libero \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir outputs \
  --num_images_in_input 2 \
  --use_proprio True \
  --use_lora True \
  --lora_rank 64 \
  --learning_rate 2e-4 \
  --use_pro_version True
```

```bash
# Evaluate on LIBERO-Spatial
CUDA_VISIBLE_DEVICES=0 python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint outputs/TriBridge-VLA-Spatial \
  --task_suite_name libero_spatial \
  --use_proprio True \
  --num_images_in_input 2 \
  --use_film False \
  --use_pro_version True
```

Training checkpoints are saved in `outputs/`, evaluation logs in `eval_logs/`, and rollout videos in `rollouts/`. Keep the repository `LICENSE` and third-party notices when redistributing the code.
