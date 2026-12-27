"""Compile Triton kernels for an NVIDIA GPU that is not present, and cost them.

``offline(arch)`` patches Triton so that launching a kernel compiles it all the
way to machine code for ``arch`` (90 = H100) with the bundled ptxas and records
it, without running anything. Arguments may be ordinary CPU tensors; Triton
specializes on their dtype, alignment and strides exactly as it would on a GPU.

``analyze(kernel)`` disassembles the result. The figure of merit is
*issue cycles*: an H100 SM has 4 schedulers that each issue one warp
instruction per cycle, so a loop body of I instructions on W warps occupies an
SM for at least I * W / 4 cycles. It ignores stalls, so it is a lower bound.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import tempfile
from collections import Counter

import triton
from triton.backends.compiler import GPUTarget
from triton.runtime import driver
from triton.runtime.jit import JITFunction

NVDISASM = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/nvdisasm")
MAX_THREADS_PER_SM = 2048
REGS_PER_SM = 65536  # 32-bit registers (256 KB)


class _FakeDriver:
    def __init__(self, arch: int) -> None:
        self.target = GPUTarget("cuda", arch, 32)

    def is_active(self):
        return True

    def get_current_target(self):
        return self.target

    def get_active_torch_device(self):
        import torch

        return torch.device("cpu")

    def get_current_device(self):
        return 0

    def get_current_stream(self, device=None):
        return 0


@contextlib.contextmanager
def offline(arch: int = 90):
    """Inside the context, kernel launches compile for ``arch`` and append to the yielded list."""
    compiled: list = []
    run = JITFunction.run

    def compile_only(self, *args, grid, warmup, **kwargs):
        k = run(self, *args, grid=grid, warmup=True, **kwargs)
        compiled.append((self.fn.__name__, kwargs, k))
        return k

    driver.set_active(_FakeDriver(arch))
    JITFunction.run = compile_only
    try:
        yield compiled
    finally:
        JITFunction.run = run


def disassemble(kernel) -> str:
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(kernel.asm["cubin"])
        f.flush()
        return subprocess.run([NVDISASM, "-c", f.name], capture_output=True, text=True, check=True).stdout


_INSTR = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)")


def analyze(kernel) -> dict:
    """Registers, shared memory, and per-loop instruction counts of a compiled kernel."""
    text = disassemble(kernel)
    nreg = 1 + max((int(x) for x in re.findall(r"\bR(\d+)\b", text)), default=0)
    labels, instrs, branches = {}, [], []
    for line in text.splitlines():
        m = re.match(r"^\s*(\.L_\w+):", line)
        if m:
            labels[m.group(1)] = len(instrs)
            continue
        m = _INSTR.match(line)
        if m:
            op = m.group(2)
            if op.startswith("BRA"):
                t = re.search(r"\((\.L_\w+)\)", line)
                if t:
                    branches.append((len(instrs), t.group(1)))
            instrs.append(op)
    loops = []
    for at, tgt in branches:
        if tgt in labels and labels[tgt] < at:
            loops.append((labels[tgt], at))
    body = max(loops, key=lambda r: r[1] - r[0], default=(0, len(instrs)))
    hot = Counter(op.split(".")[0] for op in instrs[body[0] : body[1] + 1])
    ldg = Counter(op for op in instrs[body[0] : body[1] + 1] if op.startswith("LDG"))
    warps = kernel.metadata.num_warps
    nreg = -(-nreg // 8) * 8  # allocation granularity
    per_sm = min(
        MAX_THREADS_PER_SM // (32 * warps),
        REGS_PER_SM // (nreg * 32 * warps),
        32,
    )
    if kernel.metadata.shared:
        per_sm = min(per_sm, 227 * 1024 // kernel.metadata.shared)
    return {
        "warps": warps, "regs": nreg, "shared_kb": kernel.metadata.shared / 1024,
        "programs_per_sm": per_sm, "instrs": len(instrs), "hot": sum(hot.values()),
        "spills": sum(op.startswith(("STL", "LDL")) for op in instrs),
        "issue_cycles": sum(hot.values()) * warps / 4, "ops": hot, "ldg": ldg, "ninner": len(loops),
    }
