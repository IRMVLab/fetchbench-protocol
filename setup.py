"""Build C++ fetchbench_core (pybind11 _core + C-ABI libfetchbench_core.so) via CMake."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name: str, source_dir: str = ".") -> None:
        super().__init__(name, sources=[])
        self.source_dir = str(Path(source_dir).resolve())


class CMakeBuild(build_ext):
    def build_extension(self, ext: CMakeExtension) -> None:
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        extdir = ext_fullpath.parent
        extdir.mkdir(parents=True, exist_ok=True)

        cfg = "Debug" if self.debug else "Release"
        build_temp = Path(self.build_temp) / ext.name.replace(".", "_")
        build_temp.mkdir(parents=True, exist_ok=True)

        import pybind11

        cmake_args = [
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        ]
        jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(max(1, os.cpu_count() or 1))
        build_args = ["--build", ".", "--config", cfg, "-j", jobs]

        subprocess.run(["cmake", ext.source_dir, *cmake_args], cwd=build_temp, check=True)
        subprocess.run(["cmake", *build_args], cwd=build_temp, check=True)

        # Ensure libfetchbench_core.so sits next to _core inside extdir (wheels + builds);
        # also copy back into src/ for inplace/PEP-660 editable installs (for ig_py38 ctypes & $ORIGIN RPATH).
        if self.inplace or getattr(self, "editable_mode", False):
            pkg_dir = Path(ext.source_dir) / "src" / "fetchbench_protocol"
            for so in extdir.glob("libfetchbench_core*.so*"):
                dest = pkg_dir / so.name
                if dest.resolve() != so.resolve():
                    shutil.copy2(so, dest)

    def get_outputs(self) -> list[str]:
        outs = list(super().get_outputs())
        if outs:
            extdir = Path(outs[0]).resolve().parent
            for so in sorted(extdir.glob("libfetchbench_core*.so*")):
                p = str(so)
                if p not in outs:
                    outs.append(p)
        return outs


setup(
    ext_modules=[CMakeExtension("fetchbench_protocol._core")],
    cmdclass={"build_ext": CMakeBuild},
)
