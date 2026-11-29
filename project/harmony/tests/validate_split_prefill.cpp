#include <llm/llm.hpp>
#include "Prefill.hpp"
#include <rapidjson/document.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

using namespace MNN::Transformer;
using namespace MNN::Express;
namespace fs = std::filesystem;

class ReferenceBackend : public KirinFullNpu::Backend {
public:
    ReferenceBackend(fs::path directory, const char* request, const char* reply)
        : mDirectory(std::move(directory)), mRequests("/proc/self/fd/" + std::string(request)),
          mReplies("/proc/self/fd/" + std::string(reply)) {}
    void configure(const KirinFullNpu::BackendOptions& options) override {
        mOwner = std::this_thread::get_id();
        mLimit = options.maxResidentGraphs;
        mResident.clear();
    }
    bool probe(const KirinFullNpu::Graph& graph, std::string& error) override {
        if (mOwner != std::this_thread::get_id() || mLimit != 2) {
            error = "Probe outside the driver worker or on the synchronous path";
            valid = false;
            return false;
        }
        const char* fail = std::getenv("MOBI_TEST_FAIL_PREFETCH");
        if (fail && graph.name == fail) {
            error = "injected prefetch failure";
            return false;
        }
        if (mResident.size() == size_t(mLimit)) mResident.erase(mResident.begin());
        mResident.push_back(graph.name);
        peak = std::max(peak, mResident.size());
        return true;
    }
    bool run(const KirinFullNpu::Graph& graph, const std::vector<KirinFullNpu::View>& views,
             std::vector<std::vector<float>>& outputs, std::string& error) override {
        if (mOwner != std::this_thread::get_id() ||
            (mLimit == 2 && (mResident.empty() || mResident.back() != graph.name)) ||
            (mLimit == 1 && !mResident.empty() && mResident.back() != graph.name)) {
            error = "Wrong driver thread or unexpected resident graph";
            valid = false;
            return false;
        }
        if (mResident.empty()) mResident.push_back(graph.name);
        peak = std::max(peak, mResident.size());
        for (size_t i = 0; i < views.size(); ++i) {
            std::ofstream file(mDirectory / ("input_" + std::to_string(i) + ".bin"), std::ios::binary);
            file.write(static_cast<const char*>(views[i].data), views[i].elements * sizeof(float));
            if (!file) return false;
        }
        mRequests << graph.name << std::endl;
        std::string reply;
        if (!std::getline(mReplies, reply) || reply != "ok") return false;
        for (size_t i = 0; i < graph.outputs.size(); ++i) {
            std::vector<float> payload(graph.outputs[i].elements());
            std::ifstream file(mDirectory / ("output_" + std::to_string(i) + ".bin"), std::ios::binary);
            file.read(reinterpret_cast<char*>(payload.data()), payload.size() * sizeof(float));
            if (!file) return false;
            outputs.push_back(std::move(payload));
        }
        return true;
    }
    void release() override {
        valid = valid && mOwner == std::this_thread::get_id();
        mResident.clear();
    }
    bool valid = true;
    size_t peak = 0;
private:
    fs::path mDirectory;
    std::ofstream mRequests;
    std::ifstream mReplies;
    std::thread::id mOwner;
    int mLimit = 1;
    std::vector<std::string> mResident;
};

class Trace : public Llm::PrefillExecutor {
public:
    Trace(const rapidjson::Value& plan, fs::path root) : mRoot(std::move(root)) {
        for (const auto& stage : plan.GetArray()) {
            Segment segment;
            std::vector<std::string> ports;
            for (const auto& value : stage["inputs"].GetArray()) {
                segment.inputs.emplace_back(value["tensor"].GetString());
                ports.emplace_back(value["port"].GetString());
            }
            for (const auto& value : stage["outputs"].GetArray()) {
                segment.outputs.emplace_back(value["tensor"].GetString());
            }
            mSegments.push_back(std::move(segment));
            mPorts.push_back(std::move(ports));
        }
    }
    const std::vector<Segment>& segments() const override { return mSegments; }
    void begin() override {
        ++calls;
        visited = accelerated = 0;
        mActive = true;
        if (delegate) delegate->begin();
    }
    void end() override {
        mActive = false;
        if (delegate) delegate->end();
    }
    bool run(size_t index, const VARPS& values, VARPS& outputs) override {
        if (!mActive || index != visited || values.size() != mPorts[index].size()) {
            valid = false;
            return false;
        }
        ++visited;
        if (delegate) {
            if (!delegate->run(index, values, outputs)) {
                return false;
            }
            ++accelerated;
            return true;
        }
        const auto folder = mRoot / std::to_string(calls) / ("stage_" + std::to_string(index));
        fs::create_directories(folder);
        for (size_t i = 0; i < values.size(); ++i) {
            auto* info = values[i]->getInfo();
            auto* data = values[i]->readMap<float>();
            if (!info || !data || info->type != halide_type_of<float>()) {
                valid = false;
                return false;
            }
            std::ofstream shapes(folder / (mPorts[index][i] + ".shape"));
            for (auto dim : info->dim) shapes << dim << " ";
            std::ofstream binary(folder / (mPorts[index][i] + ".bin"), std::ios::binary);
            binary.write(reinterpret_cast<const char*>(data), info->size * sizeof(float));
            valid = valid && bool(binary);
        }
        return false;
    }
    std::shared_ptr<Llm::PrefillExecutor> delegate;
    size_t calls = 0, visited = 0, accelerated = 0;
    bool valid = true;
private:
    fs::path mRoot;
    std::vector<Segment> mSegments;
    std::vector<std::vector<std::string>> mPorts;
    bool mActive = false;
};

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5 && argc != 9) {
        std::cerr << "Usage: validate_split_prefill config_cpu.json plan.json traces "
                     "[image.jpg [prefill/config.json request_fd reply_fd exchange_dir]]\n";
        return 2;
    }
    std::ifstream file(argv[2]);
    std::string text{std::istreambuf_iterator<char>(file), {}};
    rapidjson::Document plan;
    plan.Parse(text.c_str());
    if (!plan.IsArray() || plan.Size() != 30) return 2;
    auto trace = std::make_shared<Trace>(plan, argv[3]);
    std::shared_ptr<ReferenceBackend> backend;
    const bool lookahead = !std::getenv("MOBI_TEST_SYNC_PREFILL");
    const auto* minTokens = std::getenv("MOBI_TEST_PREFILL_MIN_TOKENS");
    const int minSplitTokens = minTokens ? std::atoi(minTokens) : 1;
    if (argc == 9) {
        backend = std::make_shared<ReferenceBackend>(argv[8], argv[6], argv[7]);
        auto runner = std::make_shared<OfflineNpu2::SplitPrefill>(backend,
            [](const std::string& line) { std::cout << line << std::endl; }, KirinFullNpu::Cancel{}, lookahead);
        if (!runner->load(argv[5])) return 3;
        trace->delegate = runner;
    }
    std::unique_ptr<Llm> split(Llm::createLLM(argv[1])), cpu(Llm::createLLM(argv[1]));
    if (!cpu || !split) return 2;
    split->setPrefillExecutor(trace);
    const auto opts = R"({"async":false,"sampler_type":"greedy","reuse_kv":false,"enable_debug":true})";
    if (!cpu->set_config(opts) || !split->set_config(opts) ||
        !split->set_config("{\"split_prefill_min_tokens\":" + std::to_string(minSplitTokens) + "}") ||
        !cpu->load() || !split->load()) return 3;
    int draftCalls = 0;
    split->setDebugCallback([&](const std::vector<MNN::Tensor*>&, const MNN::OperatorInfo* info) {
        if (info->name() == "hidden_states__matmul_converted") ++draftCalls;
        return true;
    }, [](const std::vector<MNN::Tensor*>&, const MNN::OperatorInfo*) { return true; });
    auto check = [&](const std::string& prompt, int limit, bool requireDraft) {
        const auto calls = trace->calls;
        const int beforeDraft = draftCalls;
        std::ostringstream a, b;
        cpu->response(prompt, &a, "", limit);
        split->response(prompt, &b, "", limit);
        const auto* ref = cpu->getContext();
        const auto* dst = split->getContext();
        const bool same = ref->output_tokens == dst->output_tokens && ref->all_seq_len == dst->all_seq_len &&
            a.str() == b.str();
        const bool routed = dst->prompt_len >= minSplitTokens;
        const bool schedule = routed ? trace->calls == calls + 1 && trace->visited == 30 &&
                (trace->delegate ? trace->accelerated == 30 : same) : trace->calls == calls && same;
        const bool pass = dst->status != LlmStatus::INTERNAL_ERROR && !dst->output_tokens.empty() &&
            trace->valid && (!backend || backend->valid) && schedule &&
            (!requireDraft || draftCalls > beforeDraft);
        std::cout << "CHECK attempted_prefills=" << trace->calls << " input_tokens=" << dst->prompt_len
                  << " output_tokens=" << dst->output_tokens.size()
                  << " eagle_calls=" << draftCalls - beforeDraft << " stages=" << (routed ? trace->visited : 0)
                  << " accelerated=" << (routed ? trace->accelerated : 0)
                  << " route=" << (routed ? "split" : "cpu") << " identical=" << same << " passed=" << pass << "\n";
        if (!same) {
            std::cout << "CPU " << a.str() << "\nCandidate " << b.str() << "\n";
        }
        return pass;
    };
    std::string longPrompt = "Summarize this paragraph in one sentence. ";
    for (int i = 0; i < 40; ++i) {
        longPrompt += "The moon orbits Earth and reflects sunlight. ";
    }
    if (!check("请用中文介绍北京的三个著名景点。", 12, true) ||
        !check(longPrompt, 8, true) || !check("一加一等于几？", 5, true)) return 4;
    if (argc >= 5 && !check("<img>" + std::string(argv[4]) + "</img>请描绘图中的动物。", 12, true)) return 5;
    cpu->set_config(R"({"reuse_kv":true})");
    split->set_config(R"({"reuse_kv":true})");
    if (!check("请用一句话讲解月球。", 8, false) || !check("再说一下地球。", 8, false)) return 6;
    if (backend) {
        std::cout << "CHECK peak_resident=" << backend->peak << " valid_driver=" << backend->valid << "\n";
        if (!std::getenv("MOBI_TEST_FAIL_PREFETCH") && backend->peak != (lookahead ? 2 : 1)) return 7;
    }
}
