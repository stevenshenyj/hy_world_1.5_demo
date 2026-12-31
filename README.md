# HY-World 1.5 demo — RDNA 4 optimization experiments

This is `rnda4_optimization`. See the [AITER setup, parallel strategies and profiling guide](hy_world15_aiter/README.md). The original reference commands remain available below. For a CUDA / RTX 5090 comparison, use [main](https://github.com/stevenshenyj/hy_world_1.5_demo/tree/main) without AITER.

Independent integration of [Tencent HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay) for interactive image-to-video inference. The `main` branch runs a single GPU, eager PyTorch, BF16, PyTorch SDPA and the original 4-step distilled generator. The `rnda4_optimization` branch adds opt-in RDNA 4 / AITER experiments.

We provide the launcher, checkpoint handling, camera controls, memory management, offline benchmark, and browser interface. The upstream pipeline, model, attention math and assets come from the pinned submodule, not a rewritten or vendored model. No weights, environment binaries, user images, or videos are included.

**Before use**, review the [Tencent HY-WorldPlay Community License and Acceptable Use Policy](https://github.com/Tencent-Hunyuan/HY-WorldPlay/blob/033ec318b275c5db8130459a964a1d6206f0bcab/License.txt), including its territorial restrictions (EU, UK and South Korea excluded), the [Wan model terms](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), and [NOTICE.txt](NOTICE.txt). Use only where permitted. Outputs are AI-generated.

## How the model fits together

```mermaid
flowchart TD
    P["Scene prompt"] --> T["UMT5-XXL · cache text features"]
    I["Reference image"] --> E["Wan2.2 VAE encoder · first latent"]
    A["Keyboard / mouse or offline pose"] --> C["Camera poses + action IDs"]
    C --> M["Select history by view overlap<br/>12 recent + 4 retrieved latents at capacity"]
    H["Latent and camera history"] --> M
    M --> K["Rebuild visual K/V once per chunk<br/>Skip for the first chunk"]
    T --> K
    T --> D["WorldPlay WAN-5B DiT<br/>30 blocks × 4 denoising steps"]
    E -->|"Fixed first slot in chunk 0"| D
    C -->|"PRoPE + action embedding"| D
    K -->|"Reuse across all 4 steps"| D
    N["Gaussian noise"] --> D
    D --> L["4 latent slots"]
    L -->|"Store for next chunk"| H
    L --> V["Stateful Wan2.2 VAE decoder"]
    V --> O["1280 × 704 RGB · 13 frames first, then 16<br/>Browser + MP4"]
```

The same DiT weights handle history reconstruction and denoising. Only the current chunk is decoded. The next chunk retrieves stored latents, not the rendered RGB frames.

## Setup

Use Linux, Python 3.12 and a BF16-capable GPU. Tested on Radeon AI PRO R9700 32 GB. The reference also accepts a CUDA PyTorch build; RTX 5090 execution is **not yet verified**. Use an NVIDIA build with native `sm_120` support for that test. Do not install a ROCm wheel on NVIDIA.

```bash
git clone --recurse-submodules https://github.com/stevenshenyj/hy_world_1.5_demo.git
cd hy_world_1.5_demo
# Already cloned? git submodule update --init HY-WorldPlay
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
# If your base environment does not supply torch + torchvision,
# install the matching pair from https://pytorch.org/get-started/locally/ first.
python -c 'import torch, torchvision; print(torch.__version__, torch.cuda.get_device_name(0))'
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The launcher uses `.venv` if present. On a shared host, select an allocated idle GPU **before** launching (`ROCR_VISIBLE_DEVICES` on AMD, `CUDA_VISIBLE_DEVICES` on NVIDIA). The engine uses logical device 0. [Environment notes](ENVIRONMENT.md) list the tested versions separately from portable requirements.

## Models and first run

```bash
# Optional: point both download and inference at an existing model directory.
# export HY_WORLD_MODELS=/absolute/path/to/weights
./run.sh fetch
./run.sh offline --scene 5 --pose 'w-3' --seed 0
```

Skip `fetch` if the weights are already present. It queries Hugging Face metadata and uses ModelScope mirrors for the large files. The two required directories under `HY_WORLD_MODELS` (default `./models`) are:

```text
Wan2.2-TI2V-5B-Diffusers/
  model_index.json
  transformer/config.json
  scheduler/  tokenizer/  text_encoder/  vae/
HY-WorldPlay/
  wan_transformer/config.json
  wan_distilled_model/model.pt
```

The first run extracts just the generator from the original checkpoint on CPU and caches `wan_distilled_model/generator_bf16.safetensors` alongside it. Allow about 70 GB of disk space, sufficient host RAM for the 42 GB checkpoint plus conversion, and write access for this first run. A preconverted checkpoint in a read-only model directory works too. Inference runs offline. First use of a fresh GPU kernel cache can be much slower than subsequent runs.

## Interactive demo

```bash
./run.sh serve --host 127.0.0.1 --port 8188
```

Open <http://127.0.0.1:8188/?scene=5> and click **Start world**. Use WASD to move, the arrow keys or drag to turn. Input is read once per chunk. Without input, generation pauses unless **Keep generating while no key is held** is checked. The controls condition the camera, not a skeletal animation system.

Only one browser can control the demo at a time. Use port forwarding for remote access. There is no authentication. Uploaded images, prompts, videos and metrics can be saved under `results/`; keep this directory private.

## Repeatable comparison

```bash
./run.sh offline --scene 5 --pose 'w-12, right-8, w-8, left-8, s-11' --seed 0
```

This produces 189 frames at 1280×704, played at 16 fps. The first chunk has 13 frames, later chunks 16. `right` rotates; `d` strafes. Each move count is in latent frames. The offline runner writes `metrics.json`, `video.mp4` and `preview.jpg` to a timestamped results directory. Record the GPU, PyTorch build and branch when comparing cards; use the same scene, seed, trajectory, and weights. Compare full-context chunks 4–11 separately from the first four. `denoise_seconds` includes history selection and K/V reconstruction, not just the four current passes. Model load, prompt encoding, and video encoding are not part of the per-chunk sum.
