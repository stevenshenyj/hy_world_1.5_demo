# Reference environment

Tested on Linux x86-64 with Python 3.12.3, one AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), PyTorch `2.15.0+rocm10.2.0` and torchvision `0.29.2+rocm10.2.0`. These are observed builds, not required public wheel URLs. Install a compatible backend-specific PyTorch stack separately; the Python requirements do not select a GPU vendor.

| Component | Observed version |
|---|---|
| Diffusers / Transformers | 0.35.0 / 4.56.0 |
| Accelerate / PEFT | 1.16.0 / 0.17.0 |
| Hugging Face Hub / safetensors | 0.34.0 / 0.8.0 |
| NumPy / SciPy / einops | 2.5.4 / 1.18.1 / 0.8.2 |
| aiohttp / imageio / imageio-ffmpeg | 3.14.5 / 2.37.0 / 0.6.0 |

`main` does not require AITER or SageAttention. The local wrapper uses PyTorch SDPA, temporarily moves UMT5 to the GPU, keeps a BF16 generator, and limits ROCm VAE Conv3D workspace by computing overlapping strips. It preserves upstream model code. CUDA and ROCm can dispatch different attention and convolution kernels; generated pixels need not be identical across platforms.
