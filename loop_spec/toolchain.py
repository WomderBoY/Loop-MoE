"""Prepare a private, checked C/CUDA toolchain. No torch or model imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import urllib.request


def verified_download(spec, target):
    target = Path(target)
    if target.exists():
        payload = target.read_bytes()
        if (
            len(payload) != spec["size"]
            or hashlib.sha256(payload).hexdigest() != spec["sha256"]
        ):
            raise ValueError(f"Cached toolchain package checksum mismatch: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in spec["urls"]:
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = response.read(spec["size"] + 1)
            if (
                len(payload) != spec["size"]
                or hashlib.sha256(payload).hexdigest() != spec["sha256"]
            ):
                raise ValueError("Toolchain package size/SHA256 mismatch")
        except (OSError, ValueError) as error:
            errors.append(f"{url}: {error}")
            continue
        temporary = target.with_suffix(target.suffix + ".partial")
        temporary.write_bytes(payload)
        temporary.replace(target)
        print(
            f"[spec-toolchain] Downloaded and SHA256-verified {spec['filename']}",
            flush=True,
        )
        return
    raise RuntimeError("Pinned Python headers unavailable: " + "; ".join(errors))


def prepare_headers(deps, spec):
    if list(sys.version_info[:2]) != spec["python"]:
        raise RuntimeError("Inkling toolchain lock requires CPython 3.12")
    if all(
        (Path(sysconfig.get_path(key)) / "Python.h").exists()
        for key in ("include", "platinclude")
    ):
        return []
    os_info = {}
    for line in Path("/etc/os-release").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            os_info[key] = value.strip('"')
    if (os_info.get("ID"), os_info.get("VERSION_ID"), platform.machine()) != (
        spec["os_id"],
        spec["os_version"],
        spec["machine"],
    ):
        raise RuntimeError(
            "Missing Python.h; the pinned private header bundle supports Ubuntu 24.04 x86_64 only"
        )
    if not shutil.which("dpkg-deb"):
        raise RuntimeError(
            "dpkg-deb is required to extract the pinned Python headers without root"
        )
    deps = Path(deps)
    bundle = deps / "downloads" / spec["filename"]
    verified_download(spec, bundle)
    destination = deps / ("python-headers-" + spec["version"])
    marker = destination / ".source-sha256"
    if destination.exists():
        if not marker.exists() or marker.read_text().strip() != spec["sha256"]:
            raise RuntimeError(
                f"Refusing to reuse an unverified header directory: {destination}"
            )
    else:
        with tempfile.TemporaryDirectory(
            prefix="python-headers-", dir=deps
        ) as temporary:
            unpacked = Path(temporary) / "unpacked"
            subprocess.run(
                ["dpkg-deb", "--extract", str(bundle), str(unpacked)], check=True
            )
            (unpacked / ".source-sha256").write_text(spec["sha256"] + "\n")
            unpacked.rename(destination)
    include = destination / "usr/include"
    if (
        not (include / "python3.12/Python.h").exists()
        or not (include / "x86_64-linux-gnu/python3.12/pyconfig.h").exists()
    ):
        raise RuntimeError("Incomplete extracted Python development headers")
    # Python's pyconfig.h redirects through the multiarch path under usr/include.
    return [str(include / "python3.12"), str(include)]


def check_headers(environment):
    compiler = shlex.split(environment.get("CC") or "cc")
    if not compiler or not shutil.which(compiler[0], path=environment["PATH"]):
        raise RuntimeError("A host C compiler is required by Triton")
    include_flags = ["-I" + sysconfig.get_path(k) for k in ("include", "platinclude")]
    source = """#include <Python.h>
#if PY_MAJOR_VERSION != 3 || PY_MINOR_VERSION != 12
#error CPython_header_version_mismatch
#endif
PyObject *probe(PyObject *value) { return value; }
"""
    subprocess.run(
        compiler + ["-fsyntax-only", "-x", "c", "-"] + include_flags,
        input=source,
        text=True,
        env=environment,
        check=True,
    )
    print("[spec-toolchain] CPython 3.12 C-header compilation check passed", flush=True)


def cuda_overlay(cuda, deps):
    """Expose pip's flat CUDA layout as a toolkit without changing wheel files."""
    cuda = Path(cuda).resolve()
    source_lib = cuda / "lib"
    if not (source_lib / "libcudart.so.13").is_file():
        raise RuntimeError("The locked CUDA13 runtime library is missing")
    overlay = Path(deps).resolve() / "cuda13-toolkit"
    library = overlay / "lib64"
    library.mkdir(parents=True, exist_ok=True)

    def link(source, destination):
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise RuntimeError(f"Stale CUDA overlay link: {destination}")
        elif destination.exists():
            raise RuntimeError(f"Refusing to replace CUDA overlay file: {destination}")
        else:
            destination.symlink_to(source, target_is_directory=source.is_dir())

    for name in ("bin", "include", "nvvm"):
        if not (cuda / name).is_dir():
            raise RuntimeError(f"Incomplete CUDA toolkit: missing {name}")
        link(cuda / name, overlay / name)
    aliases = {}
    for source in sorted(source_lib.iterdir()):
        link(source, library / source.name)
        if ".so." in source.name:
            alias = source.name.split(".so.", 1)[0] + ".so"
            aliases.setdefault(alias, set()).add(source.resolve())
    for alias, targets in aliases.items():
        if (source_lib / alias).exists():
            continue
        if len(targets) != 1:
            raise RuntimeError(f"Ambiguous CUDA linker alias {alias}: {targets}")
        link(next(iter(targets)), library / alias)
    link(library, overlay / "lib")
    return overlay


def check_cuda_link(environment):
    """Compile and link a real CUDA program, but never execute GPU operations."""
    cuda = Path(environment["CUDA_HOME"])
    source = """#include <cuda.h>
#include <cuda_runtime.h>
__global__ void probe(int *value) { *value = 1; }
int main() {
    CUdevice device;
    CUresult driver = cuDeviceGet(&device, 0);
    int *value = nullptr;
    cudaError_t runtime = cudaMalloc((void **)&value, sizeof(int));
    probe<<<1, 1>>>(value);
    cudaFree(value);
    return (int)driver + (int)runtime;
}
"""
    with tempfile.TemporaryDirectory(prefix="loop-spec-cuda-link-") as directory:
        path = Path(directory)
        (path / "probe.cu").write_text(source)
        subprocess.run(
            [
                str(cuda / "bin/nvcc"),
                "-std=c++17",
                "--gpu-architecture=sm_120",
                "--cudart=shared",
                str(path / "probe.cu"),
                "-L" + str(cuda / "lib64"),
                "-lcuda",
                "-o",
                str(path / "probe"),
            ],
            env=environment,
            check=True,
        )
    print(
        "[spec-toolchain] CUDA compile/link check passed; test executable was not run",
        flush=True,
    )


def write_environment(path, environment):
    lines = ["# Generated by loop_spec.toolchain; source before starting Python."]
    for key in (
        "PATH",
        "CPATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "LIBRARY_PATH",
        "LD_LIBRARY_PATH",
    ):
        if key in environment:
            lines.append(f"export {key}={shlex.quote(environment[key])}")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps-dir", required=True)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--headers-only", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise RuntimeError("Toolchain preparation runs only on the remote Linux server")
    lock = Path(__file__).resolve().parents[1] / "configs/loop_spec/toolchain.lock.json"
    includes = prepare_headers(
        Path(args.deps_dir).resolve(), json.loads(lock.read_text())["python_headers"]
    )
    environment = dict(os.environ)
    environment["PATH"] = (
        str(Path(sys.prefix) / "bin") + os.pathsep + environment.get("PATH", "")
    )
    if includes:
        environment["CPATH"] = os.pathsep.join(
            includes + ([environment["CPATH"]] if environment.get("CPATH") else [])
        )
    check_headers(environment)
    if not args.headers_only:
        # The locked NVIDIA wheels already contain nvcc and the CUDA headers;
        # expose them and the venv's Ninja instead of modifying system CUDA.
        cuda = Path(sysconfig.get_path("purelib")) / "nvidia/cu13"
        if (
            not (cuda / "bin/nvcc").is_file()
            or not (cuda / "include/cuda_runtime.h").is_file()
        ):
            raise RuntimeError(
                "Locked CUDA toolkit files are missing from the Inkling environment"
            )
        overlay = cuda_overlay(cuda, args.deps_dir)
        environment.update(CUDA_HOME=str(overlay), CUDA_PATH=str(overlay))
        environment["PATH"] = str(overlay / "bin") + os.pathsep + environment["PATH"]
        for key in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
            environment[key] = str(overlay / "lib64") + (
                os.pathsep + environment[key] if environment.get(key) else ""
            )
        for command in ("nvcc", "ninja"):
            executable = shutil.which(command, path=environment["PATH"])
            if not executable:
                raise RuntimeError(f"Missing {command} on the configured PATH")
            subprocess.run([executable, "--version"], check=True, env=environment)
        print(
            "[spec-toolchain] CUDA compiler and Ninja checks passed (no GPU operations)",
            flush=True,
        )
        check_cuda_link(environment)
    write_environment(args.env_file, environment)


if __name__ == "__main__":
    main()
