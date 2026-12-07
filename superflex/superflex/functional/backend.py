# https://github.dev/mit-han-lab/pvcnn/blob/master/modules/functional/backend.py

import glob
import os
import sysconfig

_cuda_home = os.path.join(sysconfig.get_paths()['purelib'], 'nvidia', 'cu13')
if os.path.isdir(_cuda_home):
    os.environ['CUDA_HOME'] = _cuda_home
    os.environ['PATH'] = os.path.join(_cuda_home, 'bin') + os.pathsep + os.environ.get('PATH', '')
os.environ.setdefault('CXX', 'g++-13')

from torch.utils.cpp_extension import load

_src_path = os.path.dirname(os.path.abspath(__file__))

_extra_ldflags = []
_cuda_lib = os.path.join(_cuda_home, 'lib')

if os.path.isdir(_cuda_lib) and not os.path.exists(os.path.join(_cuda_lib, 'libcudart.so')):
    _versioned = sorted(glob.glob(os.path.join(_cuda_lib, 'libcudart.so.*')))
    if _versioned:
        _link_dir = os.path.join(_src_path, '.cudart_link')
        os.makedirs(_link_dir, exist_ok=True)
        _stub = os.path.join(_link_dir, 'libcudart.so')
        if not os.path.islink(_stub):
            os.symlink(_versioned[-1], _stub)
        _extra_ldflags = [f'-L{_link_dir}', f'-Wl,-rpath,{_cuda_lib}']

_backend = load(name='_pvcnn_backend_superflex',
                extra_cflags=['-O3', '-std=c++20'],
                extra_cuda_cflags=['-std=c++20'],
                extra_ldflags=_extra_ldflags,
                sources=[os.path.join(_src_path,'src', f) for f in [
                    'voxelization/vox.cpp',
                    'voxelization/vox.cu',
                    'interpolate/trilinear_devox.cpp',
                    'interpolate/trilinear_devox.cu',
                    'bindings.cpp',
                ]]
                )

__all__ = ['_backend']