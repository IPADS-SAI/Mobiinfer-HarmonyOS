#pragma once

#include "OfflineNpu2.hpp"
#include "rapidjson/document.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <pthread.h>

namespace OfflineNpu2 {
class SplitPrefill final : public MNN::Transformer::Llm::PrefillExecutor {
    using VARPS = MNN::Express::VARPS;
    using Json = rapidjson::Value;
    using Graph = KirinFullNpu::Graph;
    using Port = KirinFullNpu::Port;
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    // A single thread owns prefill NNRT calls, including graph destruction.
    // Lookahead overlaps CPU work while the driver operates serially.
    class DriverWorker {
    public:
        ~DriverWorker() { stop(); }
        bool start() {
            mStop = false;
            mStarted = pthread_create(&mThread, nullptr, [](void* opaque) -> void* {
                static_cast<DriverWorker*>(opaque)->loop();
                return nullptr;
            }, this) == 0;
            return mStarted;
        }
        void post(std::function<void()> job) {
            std::unique_lock<std::mutex> lock(mMutex);
            mChanged.wait(lock, [&] { return !mBusy; });
            mBusy = true;
            mJob = std::move(job);
            mChanged.notify_all();
        }
        void wait() {
            std::unique_lock<std::mutex> lock(mMutex);
            mChanged.wait(lock, [&] { return !mBusy; });
        }
        void invoke(std::function<void()> job) {
            if (mStarted) {
                post(std::move(job));
                wait();
            } else {
                job();
            }
        }
        void stop() {
            if (!mStarted) return;
            wait();
            {
                std::lock_guard<std::mutex> lock(mMutex);
                mStop = true;
                mChanged.notify_all();
            }
            pthread_join(mThread, nullptr);
            mStarted = false;
        }
    private:
        void loop() {
            std::unique_lock<std::mutex> lock(mMutex);
            while (true) {
                mChanged.wait(lock, [&] { return mBusy || mStop; });
                if (mStop) return;
                auto job = std::move(mJob);
                lock.unlock();
                job();
                lock.lock();
                mBusy = false;
                mChanged.notify_all();
            }
        }
        pthread_t mThread{};
        std::mutex mMutex;
        std::condition_variable mChanged;
        std::function<void()> mJob;
        bool mStarted = false, mBusy = false, mStop = false;
    };
    struct Layout {
        std::vector<int> shape;
        size_t width = 1;
        bool tiled = false;
    };
    struct Stage {
        Graph graph;
        std::vector<Layout> inputs, outputs;
        int tile = 0;
    };
public:
    SplitPrefill(std::shared_ptr<KirinFullNpu::Backend> backend, KirinFullNpu::Log log,
                 KirinFullNpu::Cancel cancel, bool prefetch = true)
        : mBackend(std::move(backend)), mLog(std::move(log)), mCancel(std::move(cancel)),
          mEnableLookahead(prefetch) {}

    bool load(const std::string& path) {
        std::ifstream stream(path);
        std::string data{std::istreambuf_iterator<char>(stream), {}};
        rapidjson::Document doc;
        doc.Parse(data.c_str());
        if (doc.HasParseError() || field(doc, "format") != "qwen3_vl_split_prefill_v1" ||
            !doc.HasMember("stages") || !doc["stages"].IsArray() || doc["stages"].Size() != 30) {
            return false;
        }
        const auto root = path.substr(0, path.find_last_of('/') + 1);
        for (const auto& value : doc["stages"].GetArray()) {
            std::string name = "stage_" + std::to_string(mStages.size());
            if (field(value, "name") != name || !value.HasMember("tile") ||
                !value["tile"].IsInt() || value["tile"].GetInt() < 1 || value["tile"].GetInt() > 512 ||
                !value.HasMember("weights") || !value["weights"].IsArray() || value["weights"].Empty()) {
                return false;
            }
            Stage stage;
            stage.tile = value["tile"].GetInt();
            auto& graph = stage.graph;
            graph.name = "prefill_" + name;
            graph.weightDir = root + name;
            graph.path = graph.weightDir + "/external.omc";
            size_t bytes = 0;
            if (!addAsset(graph.path, bytes)) return false;
            for (const auto& w : value["weights"].GetArray()) {
                if (!w.IsString()) return false;
                std::string file = w.GetString();
                if (file.size() < 8 || file.find_first_not_of(
                        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.") != std::string::npos ||
                    file.compare(file.size() - 7, 7, ".weight") != 0 ||
                    !addAsset(graph.weightDir + "/" + file, bytes)) return false;
                graph.weightFiles.push_back(std::move(file));
            }
            Segment segment;
            if (!ports(value, "inputs", stage.tile, segment.inputs, graph.inputs, stage.inputs) ||
                !ports(value, "outputs", stage.tile, segment.outputs, graph.outputs, stage.outputs)) {
                return false;
            }
            mPlan.push_back(std::move(segment));
            mStages.push_back(std::move(stage));
        }
        return true;
    }

    const std::vector<Segment>& segments() const override { return mPlan; }
    void begin() override {
        mDisabled = false;
        mCompleted = 0;
        mTiming = {};
        mMeasure = mLog && mBackend->diagnosticsEnabled();
        mBegin = diagnosticTime();
        mPrefetchPending = false;
        mLookahead = mEnableLookahead && mWorker.start();
        mWorker.invoke([&] { mBackend->configure(backendOptions(mLookahead)); });
        if (mMeasure) trace("level=schedule lookahead=" + std::to_string(mLookahead) + " model_budget_bytes=" +
              std::to_string(kModelBudget));
        prefetch(0);
    }
    void end() override {
        const auto cleanup = diagnosticTime();
        mWorker.invoke([&] { mBackend->release(); });
        mWorker.stop();
        if (!mMeasure || !mBackend->diagnosticsEnabled()) return;
        const double cleanupMs = elapsed(cleanup), totalMs = elapsed(mBegin);
        trace("level=prefill_timing total_ms=" + std::to_string(totalMs) +
              " prefetch_load_ms=" + std::to_string(mTiming.prefetchMs) +
              " prefetch_wait_ms=" + std::to_string(mTiming.waitMs) +
              " input_prepare_ms=" + std::to_string(mTiming.inputMs) +
              " dispatch_ms=" + std::to_string(mTiming.dispatchMs) +
              " output_pack_ms=" + std::to_string(mTiming.outputMs) +
              " stage_release_ms=" + std::to_string(mTiming.releaseMs) +
              " inter_stage_ms=" + std::to_string(std::max(0.0, totalMs - cleanupMs - mTiming.stageMs)) +
              " cleanup_ms=" + std::to_string(cleanupMs));
        trace("segments_npu=" + std::to_string(mCompleted) + "/" + std::to_string(mStages.size()));
    }
    bool run(size_t index, const VARPS& inputs, VARPS& outputs) override {
        using namespace MNN::Express;
        using KirinFullNpu::DType;
        using KirinFullNpu::View;
        if (mDisabled || (mCancel && mCancel())) return false;
        const auto stageStart = diagnosticTime();
        const auto& stage = mStages[index];
        const auto& graph = stage.graph;
        if (inputs.size() != stage.inputs.size()) {
            return fallback(graph.name, "input count mismatch");
        }
        int tokens = 0;
        std::vector<const float*> values;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& spec = stage.inputs[i];
            auto* info = inputs[i].get() ? inputs[i]->getInfo() : nullptr;
            if (!info || info->type != halide_type_of<float>() || info->order == NC4HW4 ||
                info->dim.size() != spec.shape.size()) {
                return fallback(graph.name, "input rank, format or type mismatch");
            }
            for (size_t axis = 0; axis < spec.shape.size(); ++axis) {
                const auto n = info->dim[axis];
                if (spec.shape[axis] == -1 && tokens == 0) tokens = n;
                if (n <= 0 || n != (spec.shape[axis] == -1 ? tokens : spec.shape[axis])) {
                    return fallback(graph.name, "input shape mismatch " + mPlan[index].inputs[i]);
                }
            }
            auto* p = inputs[i]->readMap<float>();
            if (!p) return fallback(graph.name, "cannot read input");
            values.push_back(p);
        }
        if (tokens == 0) tokens = 1;
        VARPS result;
        std::vector<float*> targets;
        for (const auto& spec : stage.outputs) {
            auto shape = spec.shape;
            std::replace(shape.begin(), shape.end(), -1, tokens);
            auto v = _Input(shape, NCHW, halide_type_of<float>());
            auto* p = v->writeMap<float>();
            if (!p) return fallback(graph.name, "cannot allocate output");
            targets.push_back(p);
            result.push_back(std::move(v));
        }
        std::vector<std::vector<float>> padded(inputs.size());
        if (mMeasure) mTiming.inputMs += elapsed(stageStart);
        awaitPrefetch(graph);
        for (int base = 0; base < tokens; base += stage.tile) {
            if (mCancel && mCancel()) return fallback(graph.name, "cancelled");
            const auto count = std::min(tokens - base, stage.tile);
            std::vector<View> views;
            const auto inputsStart = diagnosticTime();
            for (size_t i = 0; i < inputs.size(); ++i) {
                const auto& spec = stage.inputs[i];
                auto* ptr = values[i] + (spec.tiled ? size_t(base) * spec.width : 0);
                const auto elements = graph.inputs[i].elements();
                if (spec.tiled && count < stage.tile) {
                    padded[i].assign(elements, 0.0f);
                    std::copy_n(ptr, count * spec.width, padded[i].data());
                    ptr = padded[i].data();
                }
                views.push_back({DType::F32, ptr, elements});
            }
            if (mMeasure) mTiming.inputMs += elapsed(inputsStart);
            std::vector<std::vector<float>> computed;
            std::string error;
            bool ok = false;
            const auto dispatchStart = diagnosticTime();
            mWorker.invoke([&] { ok = mBackend->run(graph, views, computed, error); });
            if (mMeasure) mTiming.dispatchMs += elapsed(dispatchStart);
            if (!ok || computed.size() != targets.size()) {
                return fallback(graph.name, error.empty() ? "unexpected output count" : error);
            }
            if (base + count == tokens) prefetch(index + 1);
            const auto outputsStart = diagnosticTime();
            for (size_t i = 0; i < targets.size(); ++i) {
                auto n = (stage.outputs[i].tiled ? count : 1) * stage.outputs[i].width;
                auto offset = stage.outputs[i].tiled ? base * stage.outputs[i].width : 0;
                if (computed[i].size() != graph.outputs[i].elements() ||
                    !std::all_of(computed[i].begin(), computed[i].begin() + n,
                                 [](float x) { return std::isfinite(x); })) {
                    return fallback(graph.name, "invalid output");
                }
                std::copy_n(computed[i].data(), n, targets[i] + offset);
            }
            if (mMeasure) mTiming.outputMs += elapsed(outputsStart);
        }
        if (!mLookahead) {
            const auto releaseStart = diagnosticTime();
            mWorker.invoke([&] { mBackend->releaseGraphs(); });
            if (mMeasure) mTiming.releaseMs += elapsed(releaseStart);
        }
        ++mCompleted;
        if (mMeasure) trace("level=exec_ok graph=" + graph.name + " tokens=" + std::to_string(tokens));
        outputs = std::move(result);
        if (mMeasure) mTiming.stageMs += elapsed(stageStart);
        return true;
    }

private:
    static std::string field(const Json& value, const char* key) {
        return value.IsObject() && value.HasMember(key) && value[key].IsString()
            ? value[key].GetString() : "";
    }
    static bool addAsset(const std::string& path, size_t& total) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        const auto bytes = input.tellg();
        if (bytes <= 0 || static_cast<uint64_t>(bytes) > kModelBudget - total) return false;
        total += static_cast<size_t>(bytes);
        return true;
    }
    static bool ports(const Json& stage, const char* key, int tile, std::vector<std::string>& names,
                      std::vector<Port>& ports, std::vector<Layout>& layouts) {
        if (!stage.HasMember(key) || !stage[key].IsArray() || stage[key].Empty()) return false;
        for (const auto& value : stage[key].GetArray()) {
            const auto logical = field(value, "tensor"), physical = field(value, "port");
            if (logical.empty() || physical.empty() || !value.HasMember("shape") ||
                !value["shape"].IsArray() || value["shape"].Empty()) return false;
            Layout layout;
            for (const auto& dim : value["shape"].GetArray()) {
                if (!dim.IsInt()) return false;
                const int n = dim.GetInt();
                if (n == -1) {
                    if (layout.tiled || layout.width != 1) return false;
                    layout.tiled = true;
                } else {
                    if (n < 1 || layout.width > 151936 / size_t(n)) return false;
                    layout.width *= n;
                }
                layout.shape.push_back(n);
            }
            if (!layout.tiled && (tile != 1 || layout.width < 1)) return false;
            names.push_back(logical);
            ports.push_back({physical, KirinFullNpu::DType::F32,
                {1, 1, layout.tiled ? tile : 1, static_cast<int>(layout.width)}});
            layouts.push_back(std::move(layout));
        }
        return true;
    }
    Clock::time_point diagnosticTime() const {
        return mMeasure ? Clock::now() : Clock::time_point{};
    }
    void trace(const std::string& msg) const {
        if (mMeasure && mBackend->diagnosticsEnabled()) mLog("[OFFLINE_NPU2] [NPU_PREFILL] " + msg);
    }
    static constexpr size_t kModelBudget = size_t(1) << 30;
    static KirinFullNpu::BackendOptions backendOptions(bool lookahead) {
        KirinFullNpu::BackendOptions options;
        options.maxResidentGraphs = lookahead ? 2 : 1;
        options.residentModelBytes = kModelBudget;
        options.persistentKvBytes = 0;
        options.incrementalKv = false;
        return options;
    }
    void prefetch(size_t index) {
        if (!mLookahead || index >= mStages.size() || (mCancel && mCancel())) return;
        mPrefetchPending = true;
        mWorker.post([this, index] {
            mPrefetchError.clear();
            const auto start = diagnosticTime();
            const bool ready = mBackend->probe(mStages[index].graph, mPrefetchError);
            if (mMeasure) mTiming.prefetchMs += elapsed(start);
            if (ready) mPrefetchError.clear();
            else if (mPrefetchError.empty()) mPrefetchError = "graph probe failed";
        });
    }
    void awaitPrefetch(const Graph& graph) {
        if (!mPrefetchPending) return;
        const auto start = diagnosticTime();
        mWorker.wait();
        if (mMeasure) mTiming.waitMs += elapsed(start);
        mPrefetchPending = false;
        if (mPrefetchError.empty()) return;
        mLookahead = false;
        if (mMeasure) trace("graph=" + graph.name + " level=prefetch_retry policy=single_graph reason=" + mPrefetchError);
        mWorker.invoke([&] { mBackend->configure(backendOptions(false)); });
    }
    bool fallback(const std::string& graph, const std::string& detail) {
        mWorker.invoke([&] { mBackend->release(); });
        mDisabled = true;
        if (mMeasure) trace("graph=" + graph + " level=cpu_fallback fallback to CPU reason=" + detail);
        return false;
    }
    std::shared_ptr<KirinFullNpu::Backend> mBackend;
    KirinFullNpu::Log mLog;
    KirinFullNpu::Cancel mCancel;
    std::vector<Stage> mStages;
    std::vector<Segment> mPlan;
    size_t mCompleted = 0;
    bool mDisabled = true, mMeasure = false;
    struct {
        double prefetchMs = 0, waitMs = 0, inputMs = 0, dispatchMs = 0, outputMs = 0, releaseMs = 0, stageMs = 0;
    } mTiming;
    Clock::time_point mBegin;
    std::string mPrefetchError;
    const bool mEnableLookahead;
    bool mLookahead = false, mPrefetchPending = false;
    DriverWorker mWorker;
};
} // namespace OfflineNpu2
