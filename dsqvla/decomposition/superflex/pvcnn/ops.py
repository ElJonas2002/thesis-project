"""
PVCNN voxelization ops for the SuperFlex point encoder: CUDA only, compiled on first use.

Adapted from SuperFlex (github.com/GabrielTavernini/superflex @ 15b63b2, MIT, see ../LICENSE),
whose ops come from PVCNN (github.com/mit-han-lab/pvcnn, MIT, © 2018 Zhijian Liu, Haotian Tang,
Yujun Lin; see LICENSE in this folder). The C++/CUDA sources in `src/` are copied unchanged,
including this repo's earlier local build patch.

Changes from upstream: the extension is built on the first call instead of at import, the
toolchain set-up no longer writes into the source tree, and the ops are inference only
(upstream's autograd backward passes are not wrapped).
"""
import functools
import glob
import os
import sysconfig
from pathlib import Path

import torch

# Its own name, because torch's JIT loader cannot load two extensions with the same name in one
# process, and SuperDec builds one called `_pvcnn_backend`.
EXTENSION_NAME = '_pvcnn_backend_superflex'
SOURCE_DIR = Path(__file__).resolve().parent / 'src'
SOURCES = ('voxelization/vox.cpp', 'voxelization/vox.cu', 'interpolate/trilinear_devox.cpp',
           'interpolate/trilinear_devox.cu', 'bindings.cpp')
# CUDA 13 toolkit from the pip `nvidia-*` wheels, used when installed in this environment.
PIP_CUDA_HOME = Path(sysconfig.get_paths()['purelib']) / 'nvidia' / 'cu13'
# The system g++ is newer than CUDA 13's nvcc supports.
DEFAULT_CXX = 'g++-13'


def _use_pip_cuda_toolkit():
    """
    Point torch's JIT build at the pip CUDA toolkit and g++-13.

    Must run before `torch.utils.cpp_extension` is first imported, which reads CUDA_HOME once.
    """
    os.environ.setdefault('CXX', DEFAULT_CXX)
    if PIP_CUDA_HOME.is_dir():
        os.environ['CUDA_HOME'] = str(PIP_CUDA_HOME)
        os.environ['PATH'] = str(PIP_CUDA_HOME / 'bin') + os.pathsep + os.environ.get('PATH', '')


def _cudart_link_flags(build_root):
    """
    Linker flags for a pip toolkit that only ships a versioned `libcudart.so.N`.

    The linker needs a plain `libcudart.so`, so a symlink to it is made in the build root.
    """
    cuda_lib = PIP_CUDA_HOME / 'lib'
    if not cuda_lib.is_dir() or (cuda_lib / 'libcudart.so').exists():
        return []
    versioned = sorted(glob.glob(str(cuda_lib / 'libcudart.so.*')))
    if not versioned:
        return []
    link_dir = Path(build_root) / f'{EXTENSION_NAME}_cudart'
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / 'libcudart.so'
    if not link.is_symlink():
        link.symlink_to(versioned[-1])
    return [f'-L{link_dir}', f'-Wl,-rpath,{cuda_lib}']


@functools.cache
def _backend():
    if not torch.cuda.is_available():
        raise RuntimeError('the SuperFlex PVCNN ops need a CUDA GPU')
    _use_pip_cuda_toolkit()
    from torch.utils.cpp_extension import get_default_build_root, load

    return load(name=EXTENSION_NAME, sources=[str(SOURCE_DIR / name) for name in SOURCES],
                extra_cflags=['-O3', '-std=c++20'], extra_cuda_cflags=['-std=c++20'],
                extra_ldflags=_cudart_link_flags(get_default_build_root()))


def _check_inference(*tensors):
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        raise RuntimeError('the SuperFlex PVCNN ops are inference only: run without gradients')


def avg_voxelize(features, coords, resolution):
    """
    Average the features of the points that fall in each voxel.

    `features` (B, C, N) float and integer voxel `coords` (B, 3, N) in [0, resolution) give
    (B, C, R, R, R) voxel features; empty voxels are zero.
    """
    _check_inference(features)
    batch, channels, _ = features.shape
    voxels, _, _ = _backend().avg_voxelize_forward(
        features.contiguous(), coords.int().contiguous(), resolution)
    return voxels.view(batch, channels, resolution, resolution, resolution)


def trilinear_devoxelize(voxels, coords, resolution):
    """
    Interpolate (B, C, R, R, R) voxel features trilinearly at continuous voxel `coords`
    (B, 3, N), giving (B, C, N) point features.
    """
    _check_inference(voxels)
    batch, channels = voxels.shape[:2]
    features, _, _ = _backend().trilinear_devoxelize_forward(
        resolution, False, coords[:, :3].contiguous(), voxels.contiguous().view(batch, channels, -1))
    return features
