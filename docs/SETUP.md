# Setup

Tested with Python 3.10, PyTorch 2.5.1 and CUDA 12.4 on Linux. The tokenizer runs in bfloat16, so an Ampere or newer GPU is recommended.

```bash
conda create -n relacs python=3.10 -y
conda activate relacs

# PyTorch for your CUDA version, see https://pytorch.org/get-started/previous-versions/
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Do not install the `cosmos-tokenizer` pip package; the required code is already in `cosmos_tokenizer/`.

## Pretrained tokenizer

Accept the license of [nvidia/Cosmos-0.1-Tokenizer-CV8x16x16](https://huggingface.co/nvidia/Cosmos-0.1-Tokenizer-CV8x16x16) on Hugging Face, then run:

```bash
huggingface-cli login
python download_pretrained_checkpoints.py
```

The weights are saved to `pretrained_ckpts/Cosmos-0.1-Tokenizer-CV8x16x16/`, which is where the scripts look by default (`--tokenizer_dir`).

## RELACS checkpoint

The trained model is hosted at [eraycakar/RELACS](https://huggingface.co/eraycakar/RELACS). To download it to `checkpoints/relacs.pth`:

```bash
huggingface-cli download eraycakar/RELACS relacs.pth --local-dir checkpoints
```

The checkpoint includes weights derived from the Cosmos tokenizer and is released under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
