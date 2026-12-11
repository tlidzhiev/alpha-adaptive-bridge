# Alpha-Adaptive-Bridge: Alpha-Adaptive Pixel Bridge for Overlay and Watermark Removal

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#credits">Credits</a>
</p>

## Installation

### Requirements
- Python 3.12.11
- CUDA 12.6 (optional, for GPU support)

### Setup

```bash
# Clone the repository
git clone https://github.com/tlidzhiev/alpha-adaptive-bridge.git
cd alpha-adaptive-bridge

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv --python 3.12.11
source .venv/bin/activate

# Install dependencies via uv; pick one PyTorch build:
uv sync --all-groups                  # PyTorch from PyPI (macOS: CPU/MPS)
uv sync --all-groups --extra cu126    # CUDA 12.6 (Linux/Windows)
uv sync --all-groups --extra cpu      # CPU-only (Linux/Windows), smaller download

# Install pre-commit
pre-commit install
```

`uv run` re-syncs the environment before every command, so pass the same extra to it
(`uv run --extra cu126 train ...`) or skip the sync with `uv run --no-sync ...` / `UV_NO_SYNC=1`.
Otherwise it switches PyTorch back to the PyPI build.

### CometML Configuration

CometML is used by default for experiment tracking. Create a `.comet.config` file in the project root:

```ini
[comet]
api_key=YOUR_API_KEY
workspace=YOUR_WORKSPACE
project_name=YOUR_PROJECT_NAME
```

The API key is only needed for online logging: `writer.mode` is `offline` by default.

## How To Use

To run a script (training or inference), use the following command:

```bash
uv run <script> -cn=CONFIG_NAME HYDRA_CONFIG_ARGUMENTS
```

- `<script>`: Use `train` for training or `inference` for inference
- `CONFIG_NAME`: A config file from `src/lab/configs` (`train` and `inference` by default)
- `HYDRA_CONFIG_ARGUMENTS`: Optional Hydra overrides

## Credits

The code of this project is based on the [PyTorch project template](https://github.com/Blinorot/pytorch_project_template).
