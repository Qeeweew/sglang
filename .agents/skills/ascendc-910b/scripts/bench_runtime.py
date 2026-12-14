"""Build and launch standalone 910B probes on the current PyTorch stream."""

import ctypes as C
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path


def build(out, driver):
    out.mkdir(parents=True)
    src = Path(driver).resolve().with_suffix(".asc")
    for path in (Path(driver), src, Path(__file__)):
        (out / path.name).write_bytes(path.read_bytes())
    (out / "compiler.txt").write_text(subprocess.check_output(["bisheng", "--version"], text=True))
    flags = "-O3 -std=c++17 -x asc --npu-arch=dav-2201 --cce-aicore-only --cce-auto-sync=off"
    subprocess.run(
        ["bisheng", *flags.split(), "-c", src.name, "-o", "probe.rel.o"], cwd=out, check=True
    )
    subprocess.run(
        [
            "ld.lld",
            "-m",
            "aicorelinux",
            "-Ttext",
            "0",
            "--no-mmap-output-file",
            "probe.rel.o",
            "-o",
            "probe.o",
        ],
        cwd=out,
        check=True,
    )


def require(status):
    if status:
        raise RuntimeError(f"AscendCL error {status}")


class Kernel:
    def __init__(self, stream, binary, symbol):
        self.stream = C.c_void_p(stream)
        self.acl = C.CDLL("libascendcl.so")
        self.handle, self.fn = C.c_void_p(), C.c_void_p()
        require(
            self.acl.aclrtBinaryLoadFromData(
                binary, C.c_size_t(len(binary)), None, C.byref(self.handle)
            )
        )
        require(self.acl.aclrtBinaryGetFunction(self.handle, symbol.encode(), C.byref(self.fn)))

    def __call__(self, blocks, *args):
        # Probe ABIs use only GM pointers and 64-bit scalar arguments.
        params = (C.c_uint64 * len(args))(*args)
        require(
            self.acl.aclrtLaunchKernelWithHostArgs(
                self.fn,
                blocks,
                self.stream,
                None,
                params,
                C.c_size_t(C.sizeof(params)),
                None,
                C.c_size_t(0),
            )
        )


@contextmanager
def loaded(out, symbol, args):
    import torch
    import torch_npu

    torch.npu.set_device(0)
    torch.set_num_threads(1)
    binary = (out / "probe.o").read_bytes()
    meta = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "npu": torch_npu.__version__,
        "visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "args": vars(args),
        "binary_sha256": hashlib.sha256(binary).hexdigest(),
    }
    (out / "env.json").write_text(json.dumps(meta, indent=2))
    kernel = Kernel(torch.npu.current_stream().npu_stream, binary, symbol)
    try:
        yield kernel
    finally:
        require(kernel.acl.aclrtSynchronizeStream(kernel.stream))
        require(kernel.acl.aclrtBinaryUnLoad(kernel.handle))
