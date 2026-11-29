"""Package the ARM64 output from this CMake target with its exact link inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

LIBRARIES = ("libhiai.so", "libhiai_ir.so", "libhiai_ir_build.so", "libhiai_ir_build_aipp.so")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runtime", "mnn", "hiai", "output", "strip"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.version):
        parser.error("Expected a numeric SDK version such as 1.0.0")
    args.output.mkdir(exist_ok=True, parents=True)
    dest = args.output / ("mobi-inference-harmony-arm64-" + args.version + ".zip")
    with TemporaryDirectory(dir=args.output) as temporary:
        tmp = Path(temporary)
        runtime = tmp / "libmobi_inference.so"
        subprocess.run([args.strip, "--strip-unneeded", "-o", runtime, args.runtime], check=True)
        files = {"include/mobi_inference.h": Path(__file__).parent / "include/mobi_inference.h"}
        for lib in [runtime, args.mnn] + [args.hiai / name for name in LIBRARIES]:
            with lib.open("rb") as src:
                header = src.read(20)
            if header[:6] != b"\x7fELF\x02\x01" or header[16:20] != b"\x03\x00\xb7\x00":
                raise ValueError("Expected a little-endian AArch64 shared object: " + str(lib))
            files["lib/arm64-v8a/" + lib.name] = lib
        manifest = {"version": args.version, "abi": 1, "arch": "arm64-v8a", "files": {}}
        candidate = tmp / dest.name
        with ZipFile(candidate, "w") as archive:
            def add(name, data):
                info = ZipInfo(name)
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, data)
            for name, source in sorted(files.items()):
                data = source.read_bytes()
                manifest["files"][name] = hashlib.sha256(data).hexdigest()
                add(name, data)
            add("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        try:
            os.link(candidate, dest)
        except FileExistsError:
            if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                raise ValueError("Published SDK version already exists with different bytes: " + str(dest))
        print(digest, dest)


if __name__ == "__main__":
    main()
