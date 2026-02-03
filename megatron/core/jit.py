# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import torch

from megatron.core.utils import is_torch_min_version

jit_fuser = torch.jit.script
# nvFuser is deprecated in PyTorch JIT starting from 2.2

try:
    if is_torch_min_version("2.2.0a0"):
        jit_fuser = torch.compile
except ImportError:

    def noop_decorator(func):
        return func

    jit_fuser = noop_decorator


def disable_jit_fuser() -> None:
    """Disable JIT fusion where supported by the current PyTorch version."""
    if is_torch_min_version("2.2.0a0"):
        # JIT fusion is handled by torch.compile in newer PyTorch versions.
        # There is no stable global switch that disables compile here, so this
        # is intentionally a no-op.
        return

    # For older versions, explicitly disable JIT fusers.
    if is_torch_min_version("1.10.0a0"):
        # nvfuser
        _try_set_jit_flag(torch._C._jit_set_nvfuser_enabled, False)
        _try_set_jit_flag(torch._C._jit_set_texpr_fuser_enabled, False)
        _try_set_jit_flag(torch._C._jit_override_can_fuse_on_cpu, False)
        _try_set_jit_flag(torch._C._jit_override_can_fuse_on_gpu, False)
        _try_set_jit_flag(torch._C._jit_set_profiling_executor, False)
        _try_set_jit_flag(torch._C._jit_set_profiling_mode, False)
        _try_set_jit_flag(torch._C._debug_set_autodiff_subgraph_inlining, False)
    else:
        # legacy fuser
        _try_set_jit_flag(torch._C._jit_set_profiling_mode, False)
        _try_set_jit_flag(torch._C._jit_set_profiling_executor, False)
        _try_set_jit_flag(torch._C._jit_override_can_fuse_on_cpu, False)
        _try_set_jit_flag(torch._C._jit_override_can_fuse_on_gpu, False)


def _try_set_jit_flag(fn, value: bool) -> None:
    try:
        fn(value)
    except Exception:
        # Some flags are not available on all builds or versions.
        return
