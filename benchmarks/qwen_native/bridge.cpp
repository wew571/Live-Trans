// Single-session benchmark only. Build against b13024 headers and DLLs.
#include "llama.h"
#include <chrono>
#include <memory>
#include <vector>
#include <algorithm>
#include "eagle.hpp"

struct Session {
    llama_model * model = nullptr;
    llama_sampler * sampler = nullptr;
    llama_sampler_seq_config config{};
    llama_context * ctx = nullptr;
    std::vector<llama_token> prefix;
    std::vector<uint8_t> state;
    std::unique_ptr<Eagle> eagle;

    ~Session() {
        eagle.reset();
        if (ctx) llama_free(ctx);
        if (sampler) llama_sampler_free(sampler);
        if (model) llama_model_free(model);
        llama_backend_free();
    }
};

#define API extern "C" __declspec(dllexport)

API Session * start_session(const char * path, int threads, int context, const char * draft) try {
    auto s = std::make_unique<Session>();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    s->model = llama_model_load_from_file(path, mp);
    if (!s->model) return nullptr;
    s->sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(s->sampler, llama_sampler_init_greedy());
    s->config = {0, s->sampler};
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_threads = cp.n_threads_batch = threads;
    if (draft) {
        cp.n_batch = 512;
        cp.n_ubatch = 128;
        cp.n_rs_seq = 2;
    } else {
        cp.samplers = &s->config;
        cp.n_samplers = 1;
    }
    s->ctx = llama_init_from_model(s->model, cp);
    if (draft && s->ctx) {
        s->eagle = std::make_unique<Eagle>();
        s->eagle->init(s->ctx, draft, mp, cp);
    }
    return s->ctx ? s.release() : nullptr;
} catch (...) {
    return nullptr;
}

API void end_session(Session * s) { delete s; }

API int encode(Session * s, const char * text, int bytes, llama_token * ids, int capacity) {
    return llama_tokenize(llama_model_get_vocab(s->model), text, bytes, ids, capacity, true, true);
}

// Positive result counts tokens including EOG. Zero means cancelled.
API int generate(Session * s, llama_token * ids, int n, int limit,
                 int (*emit)(const char *, int), int * stopped, double * prefill_ms,
                 int prefix, int * cached, int * proposed, int * accepted) try {
    using namespace std::chrono;
    auto ctx = s->ctx;
    if (n <= 0 || limit <= 0 || n + limit > llama_n_ctx(ctx) || n > llama_n_batch(ctx)) return -1;
    llama_memory_clear(llama_get_memory(ctx), false);
    auto e = s->eagle.get();
    if (e) llama_memory_clear(llama_get_memory(e->draft), false);
    llama_sampler_reset(s->sampler);
    auto vocab = llama_model_get_vocab(s->model);
    auto begin = steady_clock::now();
    if (prefix <= 0 || prefix >= n) return -4;
    if (s->prefix.size() == prefix && std::equal(s->prefix.begin(), s->prefix.end(), ids)) {
        if (llama_state_seq_set_data(ctx, s->state.data(), s->state.size(), 0) != s->state.size()) return -5;
        if (e) e->checkpoint(true);
        *cached = prefix;
    } else {
        s->prefix.clear();
        if (e) {
            e->feed(ids, prefix, 0);
            e->checkpoint(false);
        } else if (llama_decode(ctx, llama_batch_get_one(ids, prefix))) return -6;
        s->state.resize(llama_state_seq_get_size(ctx, 0));
        if (s->state.empty() ||
            llama_state_seq_get_data(ctx, s->state.data(), s->state.size(), 0) != s->state.size()) return -7;
        s->prefix.assign(ids, ids + prefix);
    }
    ids += prefix;
    n -= prefix;
    if (e) e->feed(ids, n, prefix);
    else if (llama_decode(ctx, llama_batch_get_one(ids, n))) return -2;
    llama_token token = llama_sampler_sample(s->sampler, ctx, -1);
    *prefill_ms = duration<double, std::milli>(steady_clock::now()-begin).count();
    int pos = prefix+n, drafted = 0, matches = 0;
    llama_token batch[3];
    for (int i = 1; i <= limit; ++i) {
        if (llama_vocab_is_eog(vocab, token)) {
            *stopped = 1;
            return i;
        }
        char buf[1024];
        int len = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, false);
        if (len < 0) return -3;
        if (!emit(buf, len)) return 0;
        if (i == limit) break;
        if (!e) {
            if (llama_decode(ctx, llama_batch_get_one(&token, 1))) return -2;
            token = llama_sampler_sample(s->sampler, ctx, -1);
            continue;
        }
        if (!drafted) {
            batch[0] = token;
            drafted = std::min(2, limit-i);
            matches = 0;
            e->propose(batch, drafted, pos, s->sampler);
            *proposed += drafted;
            e->evaluate(batch, drafted+1, pos, true);
        }
        // Each logit row predicts the next token, including one bonus row
        // when both proposals match. Never emit a draft prediction directly.
        token = llama_sampler_sample(s->sampler, ctx, matches);
        if (matches < drafted && token == batch[matches+1]) {
            ++*accepted;
            ++matches;
            continue;
        }
        if (matches < drafted && !llama_memory_seq_rm(llama_get_memory(ctx), 0, pos+matches+1, -1)) return -8;
        drafted = 0;
        e->sync(batch, matches+1, pos);
        pos += matches+1;
    }
    return limit;
} catch (...) {
    return -9;
}
