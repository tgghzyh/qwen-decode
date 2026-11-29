#pragma once

#include <memory>
#include <string>
#include <vector>

namespace qd {

class Backend;

// A batch-one decoder. The backend must outlive this object.
class Model {
public:
    Model(Backend& backend, const std::string& weights, int capacity, bool fused);
    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Appends one token to the current context. The returned logits are
    // valid until the next step or destruction of this model.
    const std::vector<float>& step(int token);
    // Appends a prompt token when its next-token distribution is not needed.
    void prefill_token(int token);
    void reset();
    int vocab_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qd
