"""Build the isolated, inference-only FlashAttention 2.8.3 fork."""
import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent.resolve()
flags = [
    "-O3", "-std=c++17", "-DFLASH_NAMESPACE=biased_flash",
    "-DFLASHATTENTION_DISABLE_BACKWARD", "-DFLASHATTENTION_DISABLE_DROPOUT",
    "-DFLASHATTENTION_DISABLE_ALIBI", "-DFLASHATTENTION_DISABLE_SOFTCAP",
    "-DFLASHATTENTION_DISABLE_LOCAL",
]
nvcc_flags = flags + [
    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
    "--threads", os.environ.get("NVCC_THREADS", "2"),
]
setup(
    name="biased-flash-attn",
    version="2.8.3.post1",
    description="FlashAttention with a per-key logit bias for DySCO inference",
    packages=["biased_flash_attn"],
    python_requires=">=3.9",
    install_requires=["torch"],
    license="BSD-3-Clause",
    license_files=["LICENSE", "csrc/cutlass/LICENSE.txt"],
    ext_modules=[CUDAExtension(
        name="biased_flash_attn_2_cuda",
        sources=["csrc/flash_attn/flash_api.cpp"] + sorted(
            str(p.relative_to(ROOT)) for p in (ROOT / "csrc/flash_attn/src").glob("flash_fwd*.cu")
        ),
        include_dirs=[str(ROOT / p) for p in
                      ["csrc/flash_attn", "csrc/flash_attn/src", "csrc/cutlass/include"]],
        extra_compile_args={"cxx": flags, "nvcc": nvcc_flags},
    )],
    cmdclass={"build_ext": BuildExtension},
)
