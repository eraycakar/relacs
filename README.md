# RELACS: Counterfactual Reward Learning for Autonomous Driving

Official code for **Counterfactual Reward Learning for Autonomous Driving** (ACCV 2026).

Eray Çakar, Shadi Hamdan, Jiazhi Yang, Tianyu Li, Hongyang Li, Fatma Güney

[[Project Page]](https://eraycakar.github.io/relacs) [[Paper]](https://arxiv.org/abs/2612.10382) [[Dataset]](https://huggingface.co/datasets/relacsdataset/COCA) [[Checkpoint]](https://huggingface.co/eraycakar/RELACS)

## Getting started

1. [Setup](docs/SETUP.md): environment and pretrained tokenizer
2. [Dataset](docs/DATASET.md): download and annotation format
3. [Training](docs/TRAINING.md)
4. [Evaluation](docs/EVALUATION.md)

## Citation

```bibtex
@inproceedings{cakar2026counterfactual,
  title     = {Counterfactual Reward Learning for Autonomous Driving},
  author    = {{\c{C}}akar, Eray and Hamdan, Shadi and Yang, Jiazhi and Li, Tianyu and Li, Hongyang and G{\"u}ney, Fatma},
  booktitle = {Asian Conference on Computer Vision (ACCV)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2612.10382}
}
```

## License

The code is released under the [MIT license](LICENSE). `cosmos_tokenizer/` contains code from the [NVIDIA Cosmos Tokenizer](https://github.com/NVIDIA/Cosmos-Tokenizer), licensed under the [Apache License 2.0](cosmos_tokenizer/LICENSE). The trained checkpoint includes weights derived from the Cosmos tokenizer and is released under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). The COCA dataset is released under the MIT license.
