# Alpha-Adaptive-Bridge: Alpha-Adaptive Pixel Bridge for Overlay and Watermark Removal

<p align="center">
  <a href="#resources">Resources</a> •
  <a href="#installation">Installation</a> •
  <a href="#preparation">Preparation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#credits">Credits</a>
</p>

## Resources

- **Final Report (RU):** [report/report.pdf](report/report.pdf)
- **Model Checkpoints:** [huggingface.co/tlidzhiev/alpha-adaptive-bridge](https://huggingface.co/tlidzhiev/alpha-adaptive-bridge)
- **Dataset (`OTR-alpha`):** [huggingface.co/datasets/tlidzhiev/otr-watermarks](https://huggingface.co/datasets/tlidzhiev/otr-watermarks)
- **Experiment Artifacts:** [Google Drive Folder](https://drive.google.com/drive/folders/1UMCDpmV12ZrsoiObYZL-2YD_qN1XTHas?usp=share_link)

## Installation

### Requirements
- Python 3.12.11
- CUDA 12.6 (used automatically on Linux/Windows; macOS uses PyPI CPU/MPS)

### Setup

```bash
# Clone the repository
git clone https://github.com/tlidzhiev/alpha-adaptive-bridge.git
cd alpha-adaptive-bridge

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies via uv
uv sync --all-groups

# Install pre-commit
pre-commit install
```

### CometML Configuration

CometML is used by default for experiment tracking. Create a `.comet.config` file in the project root:

```ini
[comet]
api_key=YOUR_API_KEY
workspace=YOUR_WORKSPACE
project_name=YOUR_PROJECT_NAME
```

The API key is only needed for online logging: `writer.mode` is `offline` by default.

## Preparation

Download and convert the pretrained I2SB checkpoint before training from scratch:

```bash
uv run scripts/convert_i2sb.py inpaint-freeform2030
```

Or download any trained checkpoint (for example, the flagship `exp12_alpha_bridge_v2_full_convlora_l1`) directly from Hugging Face:

```bash
hf download tlidzhiev/alpha-adaptive-bridge \
  --include "exp12_alpha_bridge_v2_full_convlora_l1/*" \
  --local-dir ./hf_checkpoints
```

## How To Use

### Single-GPU training

```bash
# Alpha-Adaptive Bridge (default config: train_alpha_bridge)
uv run train-alpha-bridge HYDRA_CONFIG_ARGUMENTS

# I2SB / I2SB-inpaint baseline (default config: train_i2sb)
uv run train-i2sb HYDRA_CONFIG_ARGUMENTS
```

### Multi-GPU training (DDP via `accelerate`)

```bash
# Alpha-Adaptive Bridge
uv run accelerate launch --num_processes=2 --mixed_precision=bf16 -m lab.train_alpha_bridge HYDRA_CONFIG_ARGUMENTS

# I2SB / I2SB-inpaint baseline
uv run accelerate launch --num_processes=2 --mixed_precision=bf16 -m lab.train_i2sb HYDRA_CONFIG_ARGUMENTS
```

- Default configs live in `src/lab/configs` (`train_alpha_bridge.yaml` and `train_i2sb.yaml`)
- `HYDRA_CONFIG_ARGUMENTS`: Optional Hydra overrides (e.g. `model.loss_x0_l1_weight=0.2 writer.mode=online`)

### Inference & 512 px Cross-Dataset Benchmark

```bash
# OTR-alpha evaluation (multi-GPU; use model=alpha_bridge for Alpha-Adaptive Bridge checkpoints)
uv run accelerate launch --num_processes=2 --mixed_precision=bf16 -m lab.inference \
  model=alpha_bridge \
  model.checkpoint_path=./hf_checkpoints/exp12_alpha_bridge_v2_full_convlora_l1

# 512 px cross-dataset benchmark
uv run python -m lab.eval_benchmark \
  --manifest data/pilot-restored/manifests/bench.jsonl \
  --checkpoint ./hf_checkpoints/exp12_alpha_bridge_v2_full_convlora_l1 \
  --output outputs/benchmark_512/exp12 \
  --steps 1 2 4
```

## Credits

The code of this project is based on the [PyTorch project template](https://github.com/Blinorot/pytorch_project_template).
