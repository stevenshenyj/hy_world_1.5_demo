"""Replay the same real C7 first-block activations, independently of later rollout drift."""

from copy import copy

import torch
from worldplay_ops import use_aiter


def _assemble(parts, replicated):
    if replicated:
        torch.testing.assert_close(parts[0], parts[1].to(0), atol=0, rtol=0)
        return parts[0].cpu()
    return torch.cat([part.cpu() for part in parts], dim=1)


@torch.no_grad()
def verify(engine, args, folder, data, strategies, run):
    import json

    block = engine.pipe.transformer.blocks[0]
    samples = []

    def remember(module, inputs, result):
        if engine._session["chunk"] != 7:
            return
        h, text, temb, rotary, _, rebuild, idx, views, ks = inputs
        samples.append(
            (
                h.cpu(),
                text.cpu(),
                temb.cpu(),
                tuple(t.cpu() for t in rotary),
                rebuild,
                idx,
                views.cpu(),
                ks.cpu(),
                _assemble(result[0], False),
            )
        )

    opts = copy(args)
    opts.strategy = "sp"
    with block.register_forward_hook(remember):
        run(engine, "sp", opts, folder)
    if [s[4] for s in samples] != [True, False, False, False, False]:
        raise RuntimeError("Missing C7 history or denoising inputs")
    data["block0_relative_l2"] = {}
    for strategy in strategies[1:]:
        opts.strategy = strategy
        cache = {"k": None, "v": None}
        errors = []
        with use_aiter(engine.pipe, opts):
            for h, text, temb, rotary, rebuild, idx, views, ks, reference in samples:
                outputs, kv = block(
                    h.cuda(),
                    text.cuda(),
                    temb.cuda(),
                    tuple(t.cuda() for t in rotary),
                    cache,
                    rebuild,
                    idx,
                    views.cuda(),
                    ks.cuda(),
                )
                if rebuild:
                    cache = kv
                replicated = strategy == "tp" or (strategy == "hybrid" and not rebuild)
                got = _assemble(outputs, replicated)
                if got.shape != reference.shape or not torch.isfinite(got).all():
                    raise RuntimeError(f"{strategy}: invalid first-block output")
                errors.append(
                    float(
                        (got.float() - reference.float()).norm()
                        / reference.float().norm()
                    )
                )
        data["block0_relative_l2"][strategy] = errors
        print(strategy, "C7 block 0 relative L2 vs SP:", errors)
        (folder / "block_check.json").write_text(json.dumps(data, indent=2) + "\n")
