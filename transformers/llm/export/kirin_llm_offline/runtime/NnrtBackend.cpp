#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "NnrtBackend.hpp"
#include "PortBinding.hpp"
#include "EmbeddingSlices.hpp"
#include "KvTransfer.hpp"
#include "CANNKit/hiai_helper.h"
#include "CANNKit/hiai_options.h"
#include "neural_network_runtime/neural_network_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <sys/stat.h>

namespace KirinFullNpu {
namespace {
using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

std::string returnCode(OH_NN_ReturnCode ret) {
    const char* name = ret == OH_NN_SUCCESS ? "OH_NN_SUCCESS" :
                       ret == OH_NN_FAILED ? "OH_NN_FAILED" :
                       ret == OH_NN_INVALID_PARAMETER ? "OH_NN_INVALID_PARAMETER" :
                       ret == OH_NN_MEMORY_ERROR ? "OH_NN_MEMORY_ERROR" :
                       ret == OH_NN_OPERATION_FORBIDDEN ? "OH_NN_OPERATION_FORBIDDEN" : "OH_NN_RETURN_CODE";
    return std::string(name) + "(" + std::to_string(int(ret)) + ")";
}

std::string resourceSnapshot() {
    std::string result;
    for (const char* path : {"/proc/self/status", "/proc/meminfo"}) {
        std::ifstream stream(path);
        std::string line;
        while (std::getline(stream, line)) {
            for (const char* key : {"VmRSS:", "VmSize:", "MemAvailable:", "CmaFree:"}) {
                const auto length = std::strlen(key);
                if (line.compare(0, length, key) != 0) continue;
                std::istringstream value(line.substr(length));
                size_t kib = 0;
                if (value >> kib) result += " " + std::string(key, length - 1) + "_kib=" + std::to_string(kib);
            }
        }
    }
    return result;
}

struct TensorStorage {
    NN_Tensor* handle = nullptr;
    InputSync sync;
    ~TensorStorage() { if (handle) OH_NNTensor_Destroy(&handle); }
};
struct Tensor {
    std::shared_ptr<TensorStorage> storage;
    Port port;
    size_t bytes = 0;
    // An executor's own input storage can receive deltas even when its format
    // is unavailable and it cannot safely enter the cross-executor pool.
    bool incremental = false;
};
struct DeviceGraph {
    OH_NNExecutor* executor = nullptr;
    OH_NNCompilation* compilation = nullptr;
    std::vector<Tensor> inputs, outputs;
    std::vector<size_t> inputMap, outputMap;
    size_t modelBytes = 0;
    uint64_t used = 0;
    int priority = 0;
    ~DeviceGraph() {
        inputs.clear(); outputs.clear();
        if (executor) OH_NNExecutor_Destroy(&executor);
        if (compilation) OH_NNCompilation_Destroy(&compilation);
    }
};

class NnrtBackend final : public Backend {
public:
    NnrtBackend(Log log, std::function<bool()> debug) : log(std::move(log)), debug(std::move(debug)) {}
    bool diagnosticsEnabled() const override { return log && (!debug || debug()); }
    ~NnrtBackend() override {
        release();
        if (hiaiLibrary) dlclose(hiaiLibrary);
    }
    void configure(const BackendOptions& value) override {
        resident.clear(); kvBuffers.clear(); kvBytes = 0; options = value; configured = true;
        restorePolicy();
        if (diagnosticsEnabled()) log("[FULL_NPU] level=cache_config max_graphs=" + std::to_string(effectiveGraphs) +
                     " model_budget_bytes=" + std::to_string(options.residentModelBytes) +
                     " kv_budget_bytes=" + std::to_string(effectiveKvBytes));
    }
    bool probe(const Graph& g, std::string& error) override {
        if (g.embeddingSlices.empty()) return load(g, error) != nullptr;
        std::vector<Graph> slices;
        if (!embeddingSliceGraphs(g, slices, error)) return false;
        for (const auto& part : slices) {
            bool ok = load(part, error) != nullptr;
            resident.erase(part.name);
            if (!ok) { error = part.name + ": " + error; return false; }
        }
        return true;
    }
    bool isResident(const std::string& name) const override {
        return resident.find(name) != resident.end();
    }
    void releaseGraphs() override {
        resident.clear();
        restorePolicy();
    }
    void release() override { releaseGraphs(); kvBuffers.clear(); kvBytes = 0; }
    bool run(const Graph& g, const std::vector<View>& inputs,
             std::vector<std::vector<float>>& outputs, std::string& error) override {
        outputs.clear();
        if (inputs.size() != g.inputs.size()) { error = "NNRT input count mismatch"; return false; }
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (!inputs[i].data || inputs[i].dtype != g.inputs[i].dtype || inputs[i].elements != g.inputs[i].elements()) {
                error = "NNRT input view mismatch: " + g.inputs[i].name;
                return false;
            }
        }
        if (!g.embeddingSlices.empty()) {
            std::vector<Graph> slices;
            if (!embeddingSliceGraphs(g, slices, error)) return false;
            std::vector<float> assembled(g.outputs[0].elements());
            const int hidden = g.outputs[0].shape[2];
            const size_t rows = assembled.size() / hidden;
            for (size_t i = 0; i < slices.size(); ++i) {
                std::vector<std::vector<float>> partOutputs;
                bool ok = run(slices[i], inputs, partOutputs, error);
                // The host owns the copied output, so the Gather model and
                // its device buffers are no longer needed for concatenation.
                resident.erase(slices[i].name);
                if (!ok) { error = slices[i].name + ": " + error; return false; }
                const int width = slices[i].outputs[0].shape[2];
                if (partOutputs.size() != 1 || partOutputs[0].size() != rows * width) {
                    error = slices[i].name + ": embedding output size mismatch";
                    return false;
                }
                for (size_t row = 0; row < rows; ++row)
                    std::copy_n(partOutputs[0].data() + row * width, width,
                                assembled.data() + row * hidden + g.embeddingSlices[i].begin);
            }
            outputs.push_back(std::move(assembled));
            return true;
        }
        const bool verbose = diagnosticsEnabled();
        const bool cacheHit = verbose && resident.find(g.name) != resident.end();
        auto* device = load(g, error, true);
        if (!device) return false;
        size_t kvWritten = 0, kvFull = 0;
        const auto copyBegin = verbose ? Clock::now() : Clock::time_point{};
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto& dst = device->inputs[device->inputMap[i]];
            auto* buffer = OH_NNTensor_GetDataBuffer(dst.storage->handle);
            size_t allocated = 0;
            if (!buffer || OH_NNTensor_GetSize(dst.storage->handle, &allocated) != OH_NN_SUCCESS || allocated < dst.bytes) {
                error = "Missing or undersized device input buffer"; return false;
            }
            const auto& src = inputs[i];
            size_t written = 0;
            if (!syncInput(src, g.inputs[i], dst.port.dtype, buffer, dst.incremental && options.incrementalKv,
                           dst.storage->sync, written, error)) return false;
            if (verbose && src.cacheEpoch) { kvWritten += written; kvFull += dst.bytes; }
        }
        const double copyMs = verbose ? elapsedMs(copyBegin) : 0;
        std::vector<NN_Tensor*> in, out;
        for (auto& t : device->inputs) in.push_back(t.storage->handle);
        for (auto& t : device->outputs) out.push_back(t.storage->handle);
        const auto runBegin = verbose ? Clock::now() : Clock::time_point{};
        auto ret = OH_NNExecutor_RunSync(device->executor, in.data(), in.size(), out.data(), out.size());
        const double runMs = verbose ? elapsedMs(runBegin) : 0;
        if (ret != OH_NN_SUCCESS) {
            for (auto& t : device->inputs) t.storage->sync = {};
            error = "NNRT RunSync returned " + std::to_string(int(ret)); return false;
        }
        const auto outputBegin = verbose ? Clock::now() : Clock::time_point{};
        outputs.clear();
        for (size_t index : device->outputMap) {
            auto& src = device->outputs[index];
            const void* buffer = OH_NNTensor_GetDataBuffer(src.storage->handle);
            size_t allocated = 0;
            if (!buffer || OH_NNTensor_GetSize(src.storage->handle, &allocated) != OH_NN_SUCCESS || allocated < src.bytes) {
                error = "Missing or undersized device output buffer"; return false;
            }
            outputs.emplace_back(src.port.elements()); auto& values = outputs.back();
            if (src.port.dtype == DType::F32) std::memcpy(values.data(), buffer, src.bytes);
            else if (src.port.dtype == DType::F16) {
                auto* raw = static_cast<const uint16_t*>(buffer);
                for (size_t j = 0; j < values.size(); ++j) values[j] = fromHalf(raw[j]);
            } else { error = "Unsupported integer output boundary"; return false; }
        }
        if (verbose && diagnosticsEnabled()) {
            log("[FULL_NPU] graph=" + g.name + " level=run_timing cache_hit=" + std::to_string(cacheHit) +
                " input_copy_ms=" + std::to_string(copyMs) + " run_sync_ms=" + std::to_string(runMs) +
                " output_copy_ms=" + std::to_string(elapsedMs(outputBegin)) +
                " kv_copied_bytes=" + std::to_string(kvWritten) + " kv_full_bytes=" + std::to_string(kvFull) +
                " persistent_kv_bytes=" + std::to_string(kvBytes));
        }
        return true;
    }
private:
    using InitWeights = OH_NN_ReturnCode (*)(OH_NNExecutor*, const char*);
    Log log;
    std::function<bool()> debug;
    void* hiaiLibrary = nullptr;
    InitWeights weightInit = nullptr;
    BackendOptions options;
    int effectiveGraphs = 1; // A standalone backend remains conservative until configured.
    bool configured = false;
    size_t effectiveKvBytes = 0, kvBytes = 0;
    uint64_t clock = 0;
    std::map<std::string, std::unique_ptr<DeviceGraph>> resident;
    std::map<std::string, std::shared_ptr<TensorStorage>> kvBuffers;

    InitWeights externalWeightApi(std::string& evidence) {
        if (weightInit) return weightInit;
        const char* version = HMS_HiAI_GetVersion();
        evidence = "hiai_version=" + std::string(version ? version : "unavailable");
        auto loaderError = []() {
            const char* value = dlerror();
            return std::string(value ? value : "symbol returned nullptr");
        };
        // HiAI may be local to the App's native module/loader namespace.
        // Match Lite's explicit library lookup; RTLD_DEFAULT alone misses
        // functions in RTLD_LOCAL libraries. Keep the handle until all
        // executors/compilations are destroyed, including on load failures.
        dlerror();
        if (!hiaiLibrary) hiaiLibrary = dlopen("libhiai_foundation.so", RTLD_LAZY | RTLD_LOCAL);
        if (hiaiLibrary) {
            evidence += " dlopen=success library=libhiai_foundation.so";
            dlerror();
            weightInit = reinterpret_cast<InitWeights>(dlsym(hiaiLibrary, "HMS_HiAIExecutor_InitWeights"));
            if (weightInit) evidence += " lookup=library_handle";
            else evidence += " library_symbol_error={" + loaderError() + "}";
        } else {
            evidence += " dlopen=failed loader_error={" + loaderError() + "}";
        }
        if (!weightInit) {
            // Supports runtimes exposing this API from the global scope and
            // the existing host call substitutes, without widening visibility.
            dlerror();
            weightInit = reinterpret_cast<InitWeights>(dlsym(RTLD_DEFAULT, "HMS_HiAIExecutor_InitWeights"));
            if (weightInit) evidence += " lookup=global_fallback";
            else evidence += " global_symbol_error={" + loaderError() + "}";
        }
        if (weightInit) {
            Dl_info provider {};
            if (dladdr(reinterpret_cast<void*>(weightInit), &provider) && provider.dli_fname)
                evidence += " provider=" + std::string(provider.dli_fname);
            evidence += " result=success";
        } else {
            evidence += " result=unresolved";
        }
        return weightInit;
    }

    int priority(const Graph& g) const {
        // If only two models fit, retain the expensive decoder while cycling
        // embedding/head. Keeping the head instead reloads the whole decoder.
        if (g.name == "lm_head") return 10000;
        if (g.name.find("llm_decode_") == 0 || g.name.find("llm_prefill_") == 0) return 100000 - g.start;
        return 0;
    }
    void restorePolicy() {
        const int graphs = configured ? std::max(1, options.maxResidentGraphs) : 1;
        const size_t budget = configured && options.incrementalKv ? options.persistentKvBytes : 0;
        effectiveGraphs = graphs;
        effectiveKvBytes = budget;
    }
    void evictOne() {
        auto victim = std::min_element(resident.begin(), resident.end(), [](const auto& a, const auto& b) {
            return a.second->priority != b.second->priority ? a.second->priority < b.second->priority :
                   a.second->used < b.second->used;
        });
        resident.erase(victim);
    }
    size_t residentBytes() const {
        size_t bytes = 0;
        for (const auto& item : resident) bytes += item.second->modelBytes;
        return bytes;
    }
    bool backoff(const Graph& g, const std::string& reason) {
        // Every retry removes a model or the pool, bounding recovery attempts.
        // A failed larger working set must not also discard the KV optimization
        // or poison all subsequent requests/phases with single-model residency.
        if (!resident.empty()) {
            effectiveGraphs = std::max(1, std::min(effectiveGraphs, int(resident.size())));
            evictOne();
        } else if (!kvBuffers.empty()) {
            kvBuffers.clear(); kvBytes = 0; effectiveKvBytes = 0;
        } else return false;
        if (diagnosticsEnabled()) log("[FULL_NPU] graph=" + g.name + " level=cache_backoff reason={" + reason + "}" +
                     " max_graphs=" + std::to_string(effectiveGraphs) +
                     " persistent_kv_bytes=" + std::to_string(kvBytes) +
                     " kv_budget_bytes=" + std::to_string(effectiveKvBytes) + "; retrying_after_release");
        return true;
    }

    DeviceGraph* load(const Graph& g, std::string& error, bool cacheKv = false) {
        auto previous = resident.find(g.name);
        if (previous != resident.end()) {
            previous->second->used = ++clock;
            return previous->second.get();
        }
        const bool verbose = diagnosticsEnabled();
        auto trace = [&](const std::string& text) { if (diagnosticsEnabled()) log("[FULL_NPU] graph=" + g.name + " " + text); };
        const auto begin = verbose ? Clock::now() : Clock::time_point{};
        struct stat fileInfo {};
        if (stat(g.path.c_str(), &fileInfo) != 0 || !S_ISREG(fileInfo.st_mode) || fileInfo.st_size <= 0) {
            error = "Offline graph file missing or empty: " + g.path;
            if (verbose) trace("level=error " + error);
            return nullptr;
        }
        InitWeights initWeights = nullptr;
        size_t modelBytes = size_t(fileInfo.st_size), weightBytes = 0;
        std::string weightEvidence;
        if (!g.weightDir.empty()) {
            if (g.weightFiles.empty()) { error = "External weight file list is empty"; return nullptr; }
            initWeights = externalWeightApi(weightEvidence);
            if (!initWeights) {
                error = "External-weight model requires HMS_HiAIExecutor_InitWeights; symbol lookup failed; " + weightEvidence;
                if (verbose) trace("level=error " + error);
                return nullptr;
            }
            for (const auto& name : g.weightFiles) {
                const auto path = g.weightDir + "/" + name;
                struct stat weights {};
                if (stat(path.c_str(), &weights) != 0 || !S_ISREG(weights.st_mode) || weights.st_size <= 0 ||
                    uint64_t(weights.st_size) > std::numeric_limits<size_t>::max() - modelBytes) {
                    error = "External weight file missing, empty or oversized: " + path;
                    if (verbose) trace("level=error " + error);
                    return nullptr;
                }
                modelBytes += size_t(weights.st_size); weightBytes += size_t(weights.st_size);
            }
        } else if (!g.weightFiles.empty()) { error = "External weight directory is missing"; return nullptr; }
        if (modelBytes > options.residentModelBytes) {
            error = "Offline graph exceeds the configured model-file budget: " + g.path;
            if (verbose) trace("level=error " + error);
            return nullptr;
        }
        // Reserve room before Build. Keep frequently reused LLM stages/head;
        // a pure LRU cache thrashes on a decoder cycle larger than its budget.
        while (!resident.empty() && (resident.size() >= size_t(effectiveGraphs) ||
               residentBytes() + modelBytes > options.residentModelBytes)) {
            evictOne();
        }
        const auto residentBeforeLoad = resident.size();
        auto traceLoadFailure = [&] {
            if (verbose && diagnosticsEnabled()) {
                trace("level=error reason={" + error + "} file_bytes=" + std::to_string(fileInfo.st_size) +
                      " external_weight_bytes=" + std::to_string(weightBytes) +
                      " resident_models=" + std::to_string(residentBeforeLoad) + resourceSnapshot() +
                      (weightEvidence.empty() ? "" : " " + weightEvidence));
            }
        };
        auto compatibility = HMS_HiAICompatibility_CheckFromFile(g.path.c_str());
        if (compatibility != HIAI_COMPATIBILITY_COMPATIBLE) {
            error = "Offline graph incompatible with this device: " + g.name +
                    " compatibility=" + std::to_string(int(compatibility));
            traceLoadFailure();
            return nullptr;
        }
        size_t deviceId = 0; bool selected = false; const size_t* ids = nullptr; uint32_t count = 0;
        if (OH_NNDevice_GetAllDevicesID(&ids, &count) == OH_NN_SUCCESS && ids)
            for (uint32_t i = 0; i < count; ++i) {
                const char* name = nullptr;
                if (OH_NNDevice_GetName(ids[i], &name) == OH_NN_SUCCESS && name && std::string(name) == "HIAI_F") {
                    deviceId = ids[i]; selected = true; break;
                }
            }
        if (!selected) { error = "HIAI_F NPU device not found"; return nullptr; }
        OH_NNCompilation* compilation = OH_NNCompilation_ConstructWithOfflineModelFile(g.path.c_str());
        if (!compilation) { error = "Cannot construct offline model: " + g.name; return nullptr; }
        const char* step = "OH_NNCompilation_SetDevice";
        auto ret = OH_NNCompilation_SetDevice(compilation, deviceId);
        double buildMs = 0, weightMs = 0;
        auto bandRet = OH_NN_SUCCESS;
        HiAI_ExecuteDevice order[] = {HiAI_ExecuteDevice::HIAI_EXECUTE_DEVICE_NPU};
        if (ret == OH_NN_SUCCESS) {
            step = "HMS_HiAIOptions_SetModelDeviceOrder";
            ret = HMS_HiAIOptions_SetModelDeviceOrder(compilation, order, 1);
        }
        if (ret == OH_NN_SUCCESS) {
            step = "HMS_HiAIOptions_SetFallbackMode";
            ret = HMS_HiAIOptions_SetFallbackMode(compilation, HIAI_FALLBACK_DISABLED);
        }
        if (ret == OH_NN_SUCCESS) {
            // Match the existing working ViT executor. Bandwidth preference is
            // advisory there too; it must not replace a Build failure/success.
            bandRet = HMS_HiAIOptions_SetBandMode(compilation, HIAI_BANDMODE_NORMAL);
            step = "OH_NNCompilation_Build";
            const auto buildBegin = verbose ? Clock::now() : Clock::time_point{};
            ret = OH_NNCompilation_Build(compilation);
            if (verbose) buildMs = elapsedMs(buildBegin);
        }
        if (ret != OH_NN_SUCCESS) {
            error = "step=" + std::string(step) + " ret=" + returnCode(ret) + " path=" + g.path;
            OH_NNCompilation_Destroy(&compilation);
            if (std::string(step) == "OH_NNCompilation_Build" &&
                (ret == OH_NN_FAILED || ret == OH_NN_MEMORY_ERROR) && backoff(g, error)) {
                error.clear(); return load(g, error, cacheKv);
            }
            traceLoadFailure();
            return nullptr;
        }
        std::unique_ptr<DeviceGraph> device(new DeviceGraph);
        const auto executorBegin = verbose ? Clock::now() : Clock::time_point{};
        device->executor = OH_NNExecutor_Construct(compilation);
        const double executorMs = verbose ? elapsedMs(executorBegin) : 0;
        if (initWeights) device->compilation = compilation;
        else OH_NNCompilation_Destroy(&compilation);
        if (!device->executor) {
            error = "step=OH_NNExecutor_Construct result=nullptr path=" + g.path;
            device.reset();
            if (backoff(g, error)) { error.clear(); return load(g, error, cacheKv); }
            traceLoadFailure();
            return nullptr;
        }
        if (initWeights) {
            const auto weightBegin = verbose ? Clock::now() : Clock::time_point{};
            ret = initWeights(device->executor, g.weightDir.c_str());
            if (verbose) weightMs = elapsedMs(weightBegin);
            if (ret != OH_NN_SUCCESS) {
                error = "step=HMS_HiAIExecutor_InitWeights ret=" + returnCode(ret) + " directory=" + g.weightDir;
                device.reset();
                if ((ret == OH_NN_MEMORY_ERROR || ret == OH_NN_FAILED) && backoff(g, error)) {
                    error.clear(); return load(g, error, cacheKv);
                }
                traceLoadFailure();
                return nullptr;
            }
        }
        size_t incrementalKvBytes = 0;
        int unknownKvFormats = 0;
        const auto tensorsBegin = verbose ? Clock::now() : Clock::time_point{};
        for (bool input : {true, false}) {
            size_t count = 0;
            ret = input ? OH_NNExecutor_GetInputCount(device->executor, &count) : OH_NNExecutor_GetOutputCount(device->executor, &count);
            if (ret != OH_NN_SUCCESS || !count) { error = "Cannot query NNRT port count"; return nullptr; }
            auto& tensors = input ? device->inputs : device->outputs;
            for (size_t i = 0; i < count; ++i) {
                NN_TensorDesc* desc = input ? OH_NNExecutor_CreateInputTensorDesc(device->executor, i) : OH_NNExecutor_CreateOutputTensorDesc(device->executor, i);
                Tensor tensor; const char* name = nullptr; OH_NN_DataType type = OH_NN_UNKNOWN;
                int32_t* dims = nullptr; size_t rank = 0, bytes = 0;
                bool valid = desc && OH_NNTensorDesc_GetName(desc, &name) == OH_NN_SUCCESS && name &&
                    OH_NNTensorDesc_GetDataType(desc, &type) == OH_NN_SUCCESS &&
                    OH_NNTensorDesc_GetShape(desc, &dims, &rank) == OH_NN_SUCCESS && dims && rank &&
                    OH_NNTensorDesc_GetByteSize(desc, &bytes) == OH_NN_SUCCESS;
                if (valid) {
                    tensor.port.name = name; tensor.port.shape.assign(dims, dims + rank);
                    if (type == OH_NN_FLOAT32) tensor.port.dtype = DType::F32;
                    else if (type == OH_NN_FLOAT16) tensor.port.dtype = DType::F16;
                    else if (type == OH_NN_INT8) tensor.port.dtype = DType::I8;
                    else if (type == OH_NN_INT32) tensor.port.dtype = DType::I32;
                    else valid = false;
                    valid = valid && tensor.port.elements() && bytes == tensor.port.elements() * elementSize(tensor.port.dtype);
                }
                if (valid) {
                    std::string cacheKey;
                    if (input && cacheKv && options.incrementalKv) {
                        for (const auto& logical : g.inputs) {
                            const auto& name = logical.name;
                            bool kv = name.find("past_key_") == 0 || name.find("past_value_") == 0 ||
                                      name.find("sink_key_") == 0 || name.find("sink_value_") == 0 ||
                                      name.find("recent_key_") == 0 || name.find("recent_value_") == 0;
                            if (kv && logical.shape.size() == 4 && named(tensor.port.name, name)) {
                                tensor.incremental = true;
                                if (verbose) incrementalKvBytes += bytes;
                                OH_NN_Format format{};
                                auto formatRet = OH_NNTensorDesc_GetFormat(desc, &format);
                                if (formatRet == OH_NN_SUCCESS && effectiveKvBytes) {
                                    auto canonical = tensor.port; canonical.name = name;
                                    cacheKey = std::to_string(deviceId) + " format=" + std::to_string(int(format)) + " " + description(canonical);
                                } else if (verbose && formatRet != OH_NN_SUCCESS) {
                                    ++unknownKvFormats;
                                }
                                break;
                            }
                        }
                        auto found = kvBuffers.find(cacheKey);
                        if (found != kvBuffers.end()) tensor.storage = found->second;
                    }
                    if (!tensor.storage) {
                        tensor.storage = std::make_shared<TensorStorage>();
                        tensor.storage->handle = OH_NNTensor_Create(deviceId, desc);
                        if (tensor.storage->handle && !cacheKey.empty() && bytes <= effectiveKvBytes - kvBytes) {
                            kvBuffers[cacheKey] = tensor.storage; kvBytes += bytes;
                        }
                    }
                }
                if (desc) OH_NNTensorDesc_Destroy(&desc);
                if (!valid || !tensor.storage || !tensor.storage->handle) {
                    error = "Invalid device tensor descriptor/allocation";
                    device.reset();
                    if (valid && backoff(g, error)) { error.clear(); return load(g, error, cacheKv); }
                    return nullptr;
                }
                tensor.bytes = bytes; tensors.push_back(tensor);
            }
        }
        std::vector<Port> inputPorts, outputPorts;
        for (const auto& t : device->inputs) inputPorts.push_back(t.port);
        for (const auto& t : device->outputs) outputPorts.push_back(t.port);
        const bool inputsBound = bindPorts(g.inputs, inputPorts, {}, device->inputMap, error);
        if (!inputsBound || !bindPorts(g.outputs, outputPorts, g.aliases, device->outputMap, error)) {
            if (verbose && diagnosticsEnabled()) {
                std::string ports;
                for (const auto& port : inputsBound ? outputPorts : inputPorts) {
                    if (!ports.empty()) ports += ", ";
                    ports += description(port);
                }
                trace("level=error step=bind_ports direction=" + std::string(inputsBound ? "output" : "input") +
                      " reason={" + error + "} device_ports={" + ports + "}");
            }
            return nullptr;
        }
        if (verbose && diagnosticsEnabled()) {
            trace("level=graph_ready cpu_fallback=disabled load_ms=" + std::to_string(elapsedMs(begin)) +
                  " build_ms=" + std::to_string(buildMs) + " executor_construct_ms=" + std::to_string(executorMs) +
                  " init_weights_ms=" + std::to_string(weightMs) + " prepare_tensors_ms=" + std::to_string(elapsedMs(tensorsBegin)) +
                  " file_bytes=" + std::to_string(fileInfo.st_size) + " external_weight_bytes=" + std::to_string(weightBytes) +
                  " resident_models=" + std::to_string(residentBeforeLoad) + " effective_max_graphs=" + std::to_string(effectiveGraphs) +
                  " incremental_input_bytes=" + std::to_string(incrementalKvBytes) + " persistent_pool_bytes=" + std::to_string(kvBytes) +
                  " unknown_kv_formats=" + std::to_string(unknownKvFormats) +
                  (bandRet != OH_NN_SUCCESS ? " band_mode_ret=" + returnCode(bandRet) : "") +
                  (weightEvidence.empty() ? "" : " " + weightEvidence));
        }
        device->modelBytes = modelBytes; device->used = ++clock; device->priority = priority(g);
        auto* result = device.get(); resident[g.name] = std::move(device); return result;
    }
};
} // namespace
std::unique_ptr<Backend> createNnrtBackend(Log log, std::function<bool()> debug) {
    return std::unique_ptr<Backend>(new NnrtBackend(std::move(log), std::move(debug)));
}
} // namespace KirinFullNpu
