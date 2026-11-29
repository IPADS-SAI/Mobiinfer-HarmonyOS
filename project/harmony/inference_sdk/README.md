# HarmonyOS ARM64 inference SDK

This directory owns the model lifecycle and the native C ABI used by the HarmonyOS App.
CMake builds the original NNRT, full-NPU and hybrid runtime sources directly from their
engine directories. CPU, online HiAI, offline visual chunks, full-NPU and offline_npu2
(including split prefill) use the same mode names and model-directory layout as before.
Eagle/MTP execution remains in libMNN. The App schedules the native work and owns its
ArkTS promises, token delivery, resource extraction and recording module.

The first SDK pins the private full-NPU tokenizer and stb_image revision in
`compat/` to the versions previously used by the phone App. This does not replace
the main MNN tokenizer or image decoder. Review model output before upgrading either.

## Build a release

Use the ARM64 MNN from the matching engine checkout, the production OpenHarmony NDK,
and the CANNKit headers and link library from the HarmonyOS HMS native sysroot.
Use the shared libc++ runtime, as in the App. From the engine repository root:

```sh
cmake -S project/harmony/inference_sdk -B "$SDK_BUILD" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$OH_NATIVE/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a -DOHOS_STL=c++_shared -DCMAKE_BUILD_TYPE=Release \
  -DMNN_LIBRARY="$MNN_BUILD/libMNN.so" -DHMS_SYSROOT="$HMS_SYSROOT" \
  -DSDK_VERSION=1.0.1
cmake --build "$SDK_BUILD" --target package_sdk -j6
```

The target writes a deterministic ZIP in `outputs/inference-sdk/` and prints its SHA256.
It refuses to replace different bytes at the same version. Give the ZIP location and
digest to the App maintainer. A release carries the public C header, the SDK shared
library, the matching MNN and four HiAI libraries, and a per-file hash manifest.
Consumers use their own pinned updater. Model weights, OMCs and system libraries
are distributed separately.

## ABI v1

See `include/mobi_inference.h`. Each process has one loaded model, matching the
original App lifecycle. Reserve chat and isolated-text IDs before enqueuing work.
`mobi_execute_v1` is synchronous and returns success (1) or failure (0). The token
and result callbacks receive borrowed bytes valid during the callback. The optional
performance record is per request and indicates explicitly when no measurement exists.
`mobi_online_compiles_v1` queries the backend directly. Preserve existing v1 signatures
and layouts when adding a later ABI.

In SDK 1.0.1, hybrid split-prefill packages prepare the fused vision executor,
external weights and I/O during model load. Images reuse the resident graph
until another phase takes the shared backend. A failed opportunistic preload
can be retried on the next image, so text-only requests remain usable.
