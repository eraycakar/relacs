import os

from huggingface_hub import snapshot_download

MODEL_NAMES = ["Cosmos-0.1-Tokenizer-CV8x16x16"]

for model_name in MODEL_NAMES:
    local_dir = os.path.join("pretrained_ckpts", model_name)
    os.makedirs(local_dir, exist_ok=True)
    print(f"Downloading {model_name} to {local_dir} ...")
    snapshot_download(repo_id=f"nvidia/{model_name}", local_dir=local_dir)
