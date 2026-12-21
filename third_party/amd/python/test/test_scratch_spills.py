import pytest

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def spill_before_early_exit(X, active):
    offsets = tl.arange(0, 128)
    values = tl.load(X + offsets)
    # Keep values live across a VGPR clobber to force spills before the branch.
    tl.inline_asm_elementwise(
        "s_mov_b32 $0, 0", "=s,~{v[0:31]},~{v[32:63]},~{v[64:95]},~{v[96:127]},"
        "~{v[128:159]},~{v[160:191]},~{v[192:223]},~{v[224:255]},~{memory}", [], dtype=tl.int32, is_pure=False, pack=1)
    if active:
        tl.store(X + offsets, values)


@pytest.mark.parametrize("arch", ["gfx1100", "gfx1151", "gfx1152"])
def test_scratch_spill_early_exit(arch, tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    src = ASTSource(spill_before_early_exit, signature={"X": "*i32", "active": "i32"})
    kernel = triton.compile(src, target=GPUTarget("hip", arch, 32), options={"num_warps": 4})
    assembly = kernel.asm["amdgcn"]
    assert assembly.index("scratch_store") < assembly.index("s_cbranch")
    assert "MSG_DEALLOC_VGPRS" not in assembly


@triton.jit
def copy_kernel(X, Y):
    offsets = tl.arange(0, 128)
    tl.store(Y + offsets, tl.load(X + offsets))


@pytest.mark.parametrize("arch", ["gfx942", "gfx1201"])
def test_other_architectures_keep_scratch_init_attribute(arch, tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    src = ASTSource(copy_kernel, signature={"X": "*i32", "Y": "*i32"})
    warp_size = 64 if arch == "gfx942" else 32
    kernel = triton.compile(src, target=GPUTarget("hip", arch, warp_size))
    assert '"amdgpu-no-flat-scratch-init"' in kernel.asm["llir"]
