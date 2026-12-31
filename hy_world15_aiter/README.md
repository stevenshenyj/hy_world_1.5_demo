# AITER + RDNA 4 experiments

This branch adds the optional WAN-5B backend under `hy_world15_aiter/`. The repository root still contains the single-GPU PyTorch reference. See the [model diagram and licensing notes](../README.md). Run commands from the repository root.

## Setup

Use Linux, Python 3.12, ROCm-enabled PyTorch with matching torchvision and Triton, HIP development tools (`hipcc`, headers), a C++ toolchain, and one or two `gfx1201` cards. This branch targets Radeon AI PRO R9700; it is not an RTX 5090 backend. The AITER submodule pins the source for both Triton operators and HIP Flash Attention. Do not substitute a wheel missing these operators.

```bash
git clone --branch rnda4_optimization --recurse-submodules https://github.com/stevenshenyj/hy_world_1.5_demo.git
cd hy_world_1.5_demo
./hy_world15_aiter/prepare.sh
export ROCR_VISIBLE_DEVICES=0   # replace with an allocated, idle GPU
# Optional: export HY_WORLD_MODELS=/absolute/path/to/weights
./run.sh fetch                  # skip if weights are already present
./run.sh offline --scene 5 --pose w-3 --seed 0  # prepare the slim BF16 generator
./hy_world15_aiter/run.sh check --fast
./hy_world15_aiter/run.sh flash
./hy_world15_aiter/run.sh compare --chunks 8 --fast --flash --vae conv --trace-chunk 7
```

Setup uses `.venv` at the root. `AITER_TRITON_ONLY=1` skips bulk imports, not the explicit HIP forward used by `--flash`. Core, HIP FA, and relative RoPE are built locally, not shipped as binaries. The first invocation can take substantially longer than a warm run.

## Two cards

Choose **two idle GPUs assigned to you on the same NUMA node**, with bidirectional peer access. The launcher checks PCI NUMA placement and pins CPU affinity to that node; it does not reserve GPUs or detect other users. The example device numbers are placeholders. The demo uses one process with two local shards.

```bash
export ROCR_VISIBLE_DEVICES=0,1
./hy_world15_aiter/run.sh sp --chunks 12 --fast --flash --kv-tail --vae conv
./hy_world15_aiter/run.sh sp --chunks 8 --fast --flash --kv-tail --vae conv --trace-chunk 7
./hy_world15_aiter/run.sh serve --host 127.0.0.1 --port 8189
```

For the interactive demo, open <http://127.0.0.1:8189/?scene=5> and press **Start world**. Use trusted local clients only. The original `./run.sh serve` remains a single-GPU reference.

| Mode or option | Implementation |
|---|---|
| `aiter` / `compare` | Single-GPU inference / native then accelerated on the same input. Indexed gated residual and per-latent AdaLN broadcasting. |
| `--fast` | Q/K RMSNorm, cross-attention LayerNorm and per-prompt text K/V reuse. |
| `--flash` | Non-causal BF16 HIP Flash Attention, head dimension 128. The two visual batch entries encode RoPE and PRoPE, not CFG. |
| `--vae packed` | Preserve the convolution geometry while packing causal borders. |
| `--vae single`, `fused`, `conv` | Remove redundant single-rank halos; `fused` adds channel RMSNorm + SiLU; `conv` also uses AITER NDHWC 3D convolutions. |
| `dual` | Pipeline DiT and stateful VAE decode across adjacent chunks on separate GPUs. Throughput is not first-frame latency. |
| `sp` | Split visual tokens across two cards, exchange K/V on transfer streams, overlap with projection GEMMs. `--serial-comm` is the serialized control. |
| `--kv-tail` | Reuse each history buffer across four denoising steps, writing only current positions. Temporarily park VAE state in pinned host memory at capacity. |
| `--strategy ulysses`, `tp`, `hybrid`, `ring` | Sequence/head exchange, tensor parallelism, SP history with TP denoising, or two-hop-partition attention with global LSE merging. Ring requires `--flash`. |
| `--strategy all` / `verify` | Compare five layouts on the same pair / replay identical first-block inputs at C7. Use `--flash --chunks 8` for verification. |

The [HIP relative RoPE extension](relative_rope.hip) is used for supported `gfx1201` layouts and retains eager BF16 rounding. Unsupported layouts use the original PyTorch rotation. It does not replace the camera PRoPE transformation.

## Reading the results

Outputs are local to `hy_world15_aiter/results/`. Compare unprofiled `step_s` medians over chunks 4–11 of the same 12-chunk trajectory. `dit_s` includes history reconstruction (`kv_s`) and current denoising (`denoise4_s`). Do not add them twice. Compare generated motion as well as speed: the faster numerical paths can change the trajectory, and an operator check does not prove video quality.

With `sp --trace-chunk 7`, the two DiT `.json.gz` files are per-device views from one Kineto capture with shared CPU stacks. The VAE is captured separately. `sp_rank` identifies the logical shard, not the physical device ID. Do not infer communication overlap if the exporter reports conflicting same-stream timestamps. Tracing and export perturb timings; use separate unprofiled runs.
