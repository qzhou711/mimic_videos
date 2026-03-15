# mimic_videos

A refactored, extensible implementation of the **[mimic-video](https://arxiv.org/abs/2512.15692)** framework — robot control via video diffusion model priors.

## Key Features

- **YAML-driven config** — all hyperparameters in `conf/train/*.yaml`, no re-compilation needed
- **Model Registry** — `@Registry.backbone/decoder` decorators for plugin-style extensibility
- **`RobotPolicy` Protocol** — typed `Observation → ActionChunk` inference interface
- **Unified Trainer** — single `Trainer` + `Stage1/2Strategy` (Strategy pattern), replaces two copy-pasted trainer classes
- **Bug fixes** from paper analysis:
  - Action timestep schedule now correctly implements `T_a(τ) ∝ √τ − 0.001` (`SqrtMinusEpsSchedule`)
  - Pooling mode uses explicit `PoolingMode` enum — no silent defaults

---

## ⚠️ TODO: Replace Cosmos with Any Video Model

> **The current backbone is hardcoded to NVIDIA Cosmos-Predict2.**
> The architecture is designed to be backbone-agnostic, but the abstraction is not yet complete.

**Planned:** Add a `VideoBackbone` abstract base class:

```python
class VideoBackbone(ABC):
    @abstractmethod
    def encode_frames(self, pixel_frames) -> torch.Tensor: ...

    @abstractmethod
    def decode_latents(self, latents) -> torch.Tensor: ...

    @abstractmethod
    def encode_text(self, prompt: str) -> torch.Tensor: ...

    @abstractmethod
    def extract_features(self, z_noisy, z_cond, tau_v, text_embeds) -> torch.Tensor:
        """Run one backbone forward pass and return conditioning features."""
        ...
```

Once this interface exists, `CosmosBackbone` becomes one implementation, and any other open video diffusion model (e.g. **CogVideoX**, **Wan**, **Open-Sora**, **Stable Video Diffusion**) can be dropped in by implementing the 4 abstract methods and registering it:

```python
@Registry.backbone("cogvideox")
class CogVideoXBackbone(VideoBackbone):
    ...
```

Then switch via YAML:
```yaml
model:
  backbone: cogvideox   # was: cosmos_lora
```

---

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Precompute T5 embeddings
python tools/precompute.py --output_dir precomputed/

# 2. Stage 1 — video backbone LoRA finetuning
python tools/train.py --stage 1 --config conf/train/stage1.yaml

# 3. Stage 2 — action decoder training
python tools/train.py --stage 2 \
    --config conf/train/stage2.yaml \
    --backbone_checkpoint checkpoints/stage1/final

# 4. Unit tests
pytest tests/ -v
```

---

## Project Structure

```
mimic_videos/           ← Python package
├── core/
│   ├── registry.py         # @Registry.backbone/decoder decorators
│   ├── protocol.py         # RobotPolicy Protocol + Observation/ActionChunk
│   └── noise_schedule.py   # Flow schedules (SqrtMinusEpsSchedule = paper-correct)
├── backbone/
│   ├── cosmos_backbone.py  # CosmosBackbone (Cosmos-Predict2 + LoRA)
│   └── feature_extractor.py # FeatureExtractor (multi-layer hooks, PoolingMode)
├── decoder/
│   ├── timestep_embed.py   # JointTimestepEmbedding (τ_v × τ_a bilinear)
│   └── dit_decoder.py      # DiTActionDecoder
├── policy/
│   ├── sampler.py          # EulerSampler + MidpointSampler
│   └── world_action_policy.py  # WorldActionPolicy (implements RobotPolicy)
├── data/
│   ├── video_transforms.py # ConcatCameras + NormalizeToUnitRange
│   ├── episode_dataset.py  # EpisodeDataset
│   └── datamodule.py       # VideoActionDataModule (train/val split)
└── engine/
    ├── stage.py            # Stage1Strategy + Stage2Strategy
    └── trainer.py          # Unified Trainer
conf/train/
├── stage1.yaml
└── stage2.yaml
tools/train.py              # python tools/train.py --stage 1/2 --config ...
tests/                      # 24 unit tests
```

---

## Reference

> **mimic-video: Video-Action Models for Generalizable Robot Control Beyond VLAs**  
> arXiv: [2512.15692](https://arxiv.org/abs/2512.15692)
