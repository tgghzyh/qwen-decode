#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qd {

class Backend;

// A batch-one decoder. The backend must outlive this object.
class Model {
public:
    Model(Backend& backend, const std::string& weights, int capacity, bool fused,
          int prefill_chunk = 1);
    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Appends one token to the current context. The returned logits are
    // valid until the next step, prefill call or destruction of this model.
    const std::vector<float>& step(int token);
    // Appends a non-empty prompt, returning the final row of logits. If a
    // visitor is supplied, project and visit every row in token order. The
    // visitor must consume each row before it returns; the buffer is reused.
    using LogitsVisitor = std::function<void(const std::vector<float>&)>;
    const std::vector<float>& prefill(const std::vector<int>& tokens,
                                      const LogitsVisitor& visit = {});
    // Appends a prompt token when its next-token distribution is not needed.
    void prefill_token(int token);
    void reset();
    int vocab_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qd
