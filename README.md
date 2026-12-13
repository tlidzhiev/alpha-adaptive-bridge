# Alpha-Adaptive-Bridge: Alpha-Adaptive Pixel Bridge for Overlay and Watermark Removal

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#preparation">Preparation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#credits">Credits</a>
</p>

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

Download and convert the pretrained I2SB checkpoint before training:

```bash
uv run scripts/convert_i2sb.py inpaint-freeform2030
```

## How To Use

### Single-GPU training

```bash
uv run train -cn=CONFIG_NAME HYDRA_CONFIG_ARGUMENTS
```

### Multi-GPU training (DDP via `accelerate`)

```bash
uv run accelerate launch --num_processes=2 --mixed_precision=bf16 -m lab.train -cn=CONFIG_NAME HYDRA_CONFIG_ARGUMENTS
```

- `CONFIG_NAME`: A config file from `src/lab/configs` (`train` and `inference` by default)
- `HYDRA_CONFIG_ARGUMENTS`: Optional Hydra overrides

## Credits

The code of this project is based on the [PyTorch project template](https://github.com/Blinorot/pytorch_project_template).
