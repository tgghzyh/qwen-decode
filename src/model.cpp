#include "qd/model.hpp"
#include "qd/backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace qd {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "The weight format requires IEEE 754 binary32");

std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::runtime_error("Tensor shape overflows the address space");
    return a * b;
}

std::size_t plus(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::runtime_error("Model size overflows the address space");
    return a + b;
}

std::size_t matrix_data_bytes(MatrixType type, int rows, int cols) {
    const unsigned width = type == MatrixType::F32 ? 4 : type == MatrixType::F16 ? 2 : 1;
    return product(product(rows, cols), width);
}

struct Config {
    int vocab, hidden, intermediate, layers, nq, nk, max_pos;
    float eps, theta;
    bool tied;
    bool qkv_bias = true;
    MatrixType type = MatrixType::F32;

    int head_dim() const { return hidden / nq; }
    int kv_dim() const { return nk * head_dim(); }

    std::size_t weight_bytes() const {
        const auto matrix = [&](int rows, int cols) {
            const auto scales = type == MatrixType::I8 ? product(rows, sizeof(float)) : 0;
            return plus(scales, matrix_data_bytes(type, rows, cols));
        };
        const int h = hidden, i = intermediate, k = kv_dim();
        std::size_t vectors = product(2, h); // input and post-attention norms
        if (qkv_bias) vectors = plus(vectors, plus(h, product(2, k)));
        std::size_t layer = product(vectors, sizeof(float));
        layer = plus(layer, product(2, matrix(h, h)));  // Q and output
        layer = plus(layer, product(2, matrix(k, h)));  // K and V
        layer = plus(layer, product(2, matrix(i, h)));  // gate and up
        layer = plus(layer, matrix(h, i));              // down
        const auto embeddings = product(tied ? 1 : 2, matrix(vocab, h));
        return plus(plus(embeddings, product(h, sizeof(float))), product(layers, layer));
    }
};

// Groups the lifetime of weights, work buffers and per-layer KV caches.
class Storage {
    struct Release {
        Backend* backend;
        void operator()(Ptr p) const noexcept { backend->release(p); }
    };
    Backend& backend_;
    std::vector<std::unique_ptr<float, Release>> allocations_;

public:
    explicit Storage(Backend& backend) : backend_(backend) {}
    Ptr allocate(std::size_t count) {
        product(count, sizeof(float));
        std::unique_ptr<float, Release> owned(backend_.alloc(count), Release{&backend_});
        if (!owned) throw std::bad_alloc();
        Ptr ptr = owned.get();
        allocations_.push_back(std::move(owned));
        return ptr;
    }
};

class Reader {
    std::ifstream stream_;
    std::vector<unsigned char> staging_;
    Backend& backend_;
    Storage& storage_;

    void read(void* dest, std::size_t bytes) {
        if (!stream_.read(static_cast<char*>(dest), static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("Incomplete packed weight file");
    }
    template <typename T> T scalar() {
        T value;
        read(&value, sizeof(value));
        return value;
    }
    int dimension() {
        const auto n = scalar<std::uint32_t>();
        if (!n || n > static_cast<unsigned>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Invalid dimension in packed header");
        return static_cast<int>(n);
    }

public:
    Reader(const std::string& path, Backend& backend, Storage& storage)
        : stream_(path, std::ios::binary), backend_(backend), storage_(storage) {
        if (!stream_) throw std::runtime_error("Cannot open packed weights: " + path);
    }

    Config config() {
        const std::uint32_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) != 1)
            throw std::runtime_error("This runtime requires a little-endian host");
        char magic[8];
        read(magic, sizeof(magic));
        const bool v2 = std::memcmp(magic, "QDECODE2", 8) == 0;
        if (!v2 && std::memcmp(magic, "QDECODE1", 8) != 0)
            throw std::runtime_error("Unknown packed weight format (expected QDECODE1 or QDECODE2)");
        Config c{dimension(), dimension(), dimension(), dimension(), dimension(), dimension(),
                 dimension(), scalar<float>(), scalar<float>(), false};
        auto tied = scalar<std::uint32_t>();
        if (tied > 1 || c.hidden % c.nq || c.nq % c.nk || c.head_dim() % 2 ||
            !std::isfinite(c.eps) || c.eps <= 0 || !std::isfinite(c.theta) || c.theta <= 0)
            throw std::runtime_error("Invalid decoder configuration");
        c.tied = tied == 1;
        if (v2) {
            const auto family = scalar<std::uint32_t>();
            const auto type = scalar<std::uint32_t>();
            if (family > 1 || type > static_cast<unsigned>(MatrixType::I8))
                throw std::runtime_error("Unsupported model family or packed matrix type");
            c.qkv_bias = family == 0;
            c.type = static_cast<MatrixType>(type);
        }
        const auto start = stream_.tellg();
        stream_.seekg(0, std::ios::end);
        const auto end = stream_.tellg();
        if (start < 0 || end < start ||
            static_cast<std::uintmax_t>(end - start) != c.weight_bytes())
            throw std::runtime_error("Packed weight file size does not match its header");
        stream_.seekg(start);
        return c;
    }

    Ptr payload(std::size_t bytes) {
        // Each allocation starts aligned even when the preceding matrix had
        // an odd number of half or byte weights. The file has no padding.
        Ptr dest = storage_.allocate(bytes / sizeof(float) + (bytes % sizeof(float) != 0));
        constexpr std::size_t chunk_bytes = 4u << 20;
        const auto chunk = std::min(bytes, chunk_bytes);
        if (staging_.size() < chunk) staging_.resize(chunk);
        for (std::size_t offset = 0; offset < bytes;) {
            const auto n = std::min(chunk, bytes - offset);
            read(staging_.data(), n);
            backend_.upload_bytes(reinterpret_cast<unsigned char*>(dest) + offset, staging_.data(), n);
            offset += n;
        }
        return dest;
    }
    Ptr tensor(std::size_t count) { return payload(product(count, sizeof(float))); }
    Matrix matrix(MatrixType type, int rows, int cols) {
        const float* scales = type == MatrixType::I8 ? tensor(rows) : nullptr;
        return {type, payload(matrix_data_bytes(type, rows, cols)), scales, rows, cols};
    }
};

struct Layer {
    Ptr input_norm, post_norm, qb, kb, vb;
    Matrix qw, kw, vw, ow, gate_w, up_w, down_w;
    Ptr kc, vc;
};

}  // namespace

struct Model::Impl {
    Backend& backend;
    Storage storage;
    Config c{};
    int capacity;
    bool fused;
    int pos = 0;
    Matrix embedding, head;
    Ptr final_norm;
    std::vector<Layer> layers;
    Ptr hidden, norm, query, context, branch, sum, gate, up, logits;
    std::vector<float> host_logits;

    Impl(Backend& backend, const std::string& path, int capacity, bool fused)
        : backend(backend), storage(backend), capacity(capacity), fused(fused) {
        Reader reader(path, backend, storage);
        c = reader.config();
        if (capacity <= 0 || capacity > c.max_pos)
            throw std::invalid_argument("Context capacity is outside the model's position limit");
        const int h = c.hidden, k = c.kv_dim(), i = c.intermediate;
        const auto kv_cache_size = product(capacity, k);
        embedding = reader.matrix(c.type, c.vocab, h);
        layers.reserve(c.layers);
        for (int index = 0; index < c.layers; ++index) {
            Layer layer;
            layer.input_norm = reader.tensor(h);
            layer.qw = reader.matrix(c.type, h, h);
            layer.qb = c.qkv_bias ? reader.tensor(h) : nullptr;
            layer.kw = reader.matrix(c.type, k, h);
            layer.kb = c.qkv_bias ? reader.tensor(k) : nullptr;
            layer.vw = reader.matrix(c.type, k, h);
            layer.vb = c.qkv_bias ? reader.tensor(k) : nullptr;
            layer.ow = reader.matrix(c.type, h, h);
            layer.post_norm = reader.tensor(h);
            layer.gate_w = reader.matrix(c.type, i, h);
            layer.up_w = reader.matrix(c.type, i, h);
            layer.down_w = reader.matrix(c.type, h, i);
            layer.kc = storage.allocate(kv_cache_size);
            layer.vc = storage.allocate(kv_cache_size);
            layers.push_back(layer);
        }
        final_norm = reader.tensor(h);
        head = c.tied ? embedding : reader.matrix(c.type, c.vocab, h);
        hidden = storage.allocate(h);
        norm = storage.allocate(h);
        query = storage.allocate(h);
        context = storage.allocate(h);
        branch = storage.allocate(h);
        sum = storage.allocate(h);
        gate = storage.allocate(i);
        up = storage.allocate(i);
        logits = storage.allocate(c.vocab);
        host_logits.resize(c.vocab);
    }

    void forward(int token, bool need_logits) {
        if (token < 0 || token >= c.vocab) throw std::out_of_range("Token outside vocabulary");
        if (pos >= capacity) throw std::out_of_range("KV cache capacity exceeded");
        const int h = c.hidden, i = c.intermediate, k = c.kv_dim();
        const auto offset = static_cast<std::size_t>(pos) * k;
        backend.embedding(hidden, embedding, token);
        for (const auto& layer : layers) {
            Ptr key = layer.kc + offset, value = layer.vc + offset;
            backend.rms(norm, hidden, layer.input_norm, h, c.eps);
            backend.packed_linear(query, norm, layer.qw, layer.qb);
            backend.packed_linear(key, norm, layer.kw, layer.kb);
            backend.packed_linear(value, norm, layer.vw, layer.vb);
            backend.rope(query, key, c.nq, c.nk, c.head_dim(), pos, c.theta);
            backend.attention(context, query, layer.kc, layer.vc, c.nq, c.nk, c.head_dim(), pos + 1);
            backend.packed_linear(branch, context, layer.ow, nullptr);
            if (fused) {
                backend.residual_rms(sum, norm, hidden, branch, layer.post_norm, h, c.eps);
            } else {
                backend.add(sum, hidden, branch, h);
                backend.rms(norm, sum, layer.post_norm, h, c.eps);
            }
            backend.packed_linear(gate, norm, layer.gate_w, nullptr);
            backend.packed_linear(up, norm, layer.up_w, nullptr);
            backend.swiglu(gate, gate, up, i);
            backend.packed_linear(branch, gate, layer.down_w, nullptr);
            backend.add(hidden, sum, branch, h);
        }
        if (need_logits) {
            backend.rms(norm, hidden, final_norm, h, c.eps);
            backend.packed_linear(logits, norm, head, nullptr);
            backend.download(host_logits.data(), logits, c.vocab);
        }
        ++pos;
    }
};

Model::Model(Backend& backend, const std::string& weights, int capacity, bool fused)
    : impl_(std::make_unique<Impl>(backend, weights, capacity, fused)) {}
Model::~Model() = default;
const std::vector<float>& Model::step(int token) {
    impl_->forward(token, true);
    return impl_->host_logits;
}
void Model::prefill_token(int token) { impl_->forward(token, false); }
void Model::reset() { impl_->pos = 0; }
int Model::vocab_size() const { return impl_->c.vocab; }

}  // namespace qd
