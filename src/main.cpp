#include "qd/backend.hpp"
#include "qd/model.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Options {
    std::string weights, backend = "cpu", matvec = "auto", dump;
    std::vector<int> tokens;
    int generate = 1, capacity = 0, repeats = 1, prefill_chunk = 1;
    bool fused = true, benchmark = false, project_all = false;
};

int nonnegative(const std::string& s) {
    int n = 0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || n < 0)
        throw std::invalid_argument("expected a nonnegative integer: " + s);
    return n;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--unfused") { o.fused = false; continue; }
        if (key == "--benchmark") { o.benchmark = true; continue; }
        if (key == "--project-all") { o.project_all = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + key);
        std::string v = argv[i];
        if (key == "--model") o.weights = v;
        else if (key == "--backend") o.backend = v;
        else if (key == "--matvec") o.matvec = v;
        else if (key == "--generate") o.generate = nonnegative(v);
        else if (key == "--prefill-chunk") {
            o.prefill_chunk = nonnegative(v);
            if (!o.prefill_chunk) throw std::invalid_argument("--prefill-chunk must be positive");
        }
        else if (key == "--context") {
            o.capacity = nonnegative(v);
            if (o.capacity == 0) throw std::invalid_argument("context must be positive");
        } else if (key == "--repeat") o.repeats = nonnegative(v);
        else if (key == "--logits") o.dump = v;
        else if (key == "--tokens") {
            if (v == "-" && !std::getline(std::cin, v))
                throw std::invalid_argument("expected comma-separated token IDs on stdin");
            std::size_t start = 0;
            do {
                auto end = v.find(',', start);
                o.tokens.push_back(nonnegative(v.substr(start, end - start)));
                if (end == std::string::npos) break;
                start = end + 1;
            } while (true);
        } else throw std::invalid_argument("unknown option: " + key);
    }
    if (o.weights.empty() || o.tokens.empty()) throw std::invalid_argument("--model and --tokens are required");
    if (o.matvec != "auto" && o.matvec != "native")
        throw std::invalid_argument("--matvec must be auto or native");
    auto steps = static_cast<std::int64_t>(o.tokens.size()) + std::max(o.generate - 1, 0);
    if (steps > std::numeric_limits<int>::max()) throw std::invalid_argument("sequence too long");
    if (!o.capacity) o.capacity = static_cast<int>(steps);
    if (steps > o.capacity) throw std::invalid_argument("requested sequence exceeds context");
    if (o.repeats < 1 || (!o.benchmark && o.repeats != 1)) throw std::invalid_argument("--repeat requires --benchmark and a positive count");
    if (o.benchmark && (!o.dump.empty() || o.generate < 2)) throw std::invalid_argument("benchmark requires at least two output tokens and no logits dump");
    return o;
}

int greedy(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
struct Sample { std::vector<int> ids; double prompt_ms, decode_ms; };

Sample run(qd::Model& model, const Options& o, std::ofstream* dump) {
    Sample s;
    s.ids.reserve(o.generate);
    model.reset();
    qd::Model::LogitsVisitor visit;
    if (dump) {
        visit = [dump](const std::vector<float>& logits) {
            dump->write(reinterpret_cast<const char*>(logits.data()),
                        static_cast<std::streamsize>(logits.size() * sizeof(float)));
        };
    } else if (o.project_all) {
        visit = [](const std::vector<float>&) {};
    }
    auto begin = Clock::now();
    const auto& last = model.prefill(o.tokens, visit);
    if (o.generate) s.ids.push_back(greedy(last));
    auto first = Clock::now();
    for (int i = 1; i < o.generate; ++i) {
        const auto& logits = model.step(s.ids.back());
        if (dump) visit(logits);
        s.ids.push_back(greedy(logits));
    }
    auto end = Clock::now();
    s.prompt_ms = ms(begin, first);
    s.decode_ms = ms(first, end);
    return s;
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "qwen-decode --model PATH --tokens ID[,ID...]|- [--backend cpu|cuda] "
                         "[--generate N] [--context N] [--unfused] [--logits FILE] "
                         "[--prefill-chunk N] [--project-all] [--matvec auto|native] "
                         "[--benchmark --repeat N]\n";
            return 0;
        }
        auto o = parse(argc, argv);
        if (!o.dump.empty() && std::filesystem::exists(o.dump) &&
            std::filesystem::equivalent(o.weights, o.dump))
            throw std::invalid_argument("logits output overlaps input weights");
        std::unique_ptr<qd::Backend> backend;
        if (o.backend == "cpu") backend = qd::make_cpu();
#ifdef QD_CUDA
        else if (o.backend == "cuda") backend = qd::make_cuda(o.matvec == "native");
#endif
        else throw std::invalid_argument("backend unavailable: " + o.backend);
        const auto free_before = o.benchmark ? backend->free_device_bytes() : 0;
        const int chunk = std::min(o.prefill_chunk, static_cast<int>(o.tokens.size()));
        qd::Model model(*backend, o.weights, o.capacity, o.fused, chunk);
        for (int id : o.tokens) if (id >= model.vocab_size()) throw std::invalid_argument("token outside vocabulary");
        std::ofstream dump;
        if (!o.dump.empty()) {
            dump.exceptions(std::ios::failbit | std::ios::badbit);
            dump.open(o.dump, std::ios::binary);
        }
        backend->sync();
        if (o.benchmark) run(model, o, nullptr);
        const auto free_warm = o.benchmark ? backend->free_device_bytes() : 0;
        Sample last;
        std::vector<double> ttft, itl;
        for (int r = 0; r < o.repeats; ++r) {
            last = run(model, o, o.dump.empty() ? nullptr : &dump);
            if (o.benchmark) {
                ttft.push_back(last.prompt_ms);
                itl.push_back(last.decode_ms / (o.generate - 1));
            }
        }
        if (dump.is_open()) dump.close();
        auto array = [](const auto& values) {
            std::cout << "[";
            bool first = true;
            for (auto v : values) {
                if (!first) std::cout << ",";
                std::cout << v;
                first = false;
            }
            std::cout << "]";
        };
        std::cout << std::setprecision(9) << "{\"generated_ids\":";
        array(last.ids);
        if (o.benchmark) {
            std::cout << ",\"prefill_chunk\":" << chunk;
            std::cout << ",\"ttft_ms\":"; array(ttft);
            std::cout << ",\"itl_ms\":"; array(itl);
            if (free_before && free_warm && free_before >= free_warm)
                std::cout << ",\"device_free_delta_bytes\":" << free_before - free_warm;
        }
        std::cout << "}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "qwen-decode: " << e.what() << '\n';
        return 1;
    }
}
