"""Validate the explicitly assigned GPUs before loading the RDNA 4 backend."""

import os
import runpy
import sys
from pathlib import Path

import torch


def check_devices(count):
    if not torch.version.hip or torch.cuda.device_count() != count:
        raise SystemExit(
            f"Expected {count} visible ROCm GPU(s). Check ROCR_VISIBLE_DEVICES."
        )
    addresses = []
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        if props.gcnArchName.split(":")[0] != "gfx1201":
            raise SystemExit(f"GPU {index} is not gfx1201: {props.gcnArchName}")
        addresses.append(
            f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        )
    os.environ["WORLDPLAY_PCI"] = ",".join(addresses)
    print("GPU PCI addresses:", addresses)
    if count != 2:
        return
    nodes = {
        int((Path("/sys/bus/pci/devices") / addr / "numa_node").read_text())
        for addr in addresses
    }
    if len(nodes) != 1 or -1 in nodes or len(set(addresses)) != 2:
        raise SystemExit(
            f"Two distinct GPUs on the same known NUMA node are required: {addresses}, {nodes}"
        )
    node = nodes.pop()
    cpus = {
        int(p.name[3:])
        for p in Path(f"/sys/devices/system/node/node{node}").glob("cpu[0-9]*")
    }
    allowed = cpus & os.sched_getaffinity(0)
    if not allowed:
        raise SystemExit(f"No CPUs available on GPU NUMA node {node}")
    os.sched_setaffinity(0, allowed)
    os.environ["WORLDPLAY_NUMA"] = str(node)
    print("NUMA node:", node)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    check_devices(2 if mode in ("sp", "dual", "serve") else 1)
    # Build the core binding before calling the standalone HIP FA wrapper.
    import aiter.ops.enum  # noqa: F401

    if mode == "serve":
        del sys.argv[1]
    script = "serve.py" if mode == "serve" else "trial.py"
    runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")
