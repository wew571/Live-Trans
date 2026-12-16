// Single session per helper process. Build against b13024 headers and DLLs.
#include "llama.h"
#include <chrono>
#include <memory>
#include <vector>
#include <algorithm>
#include "eagle.hpp"

struct Session {
    llama_model * model = nullptr;
    llama_sampler * sampler = nullptr;
    int draft_limit = 0;
    llama_context * ctx = nullptr;
    std::vector<llama_token> prefix;
    std::vector<llama_token> continuation;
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

API int qwen_bridge_abi() { return 4; }

struct Sampling {
    float temperature;
    int top_k;
    float top_p;
    float min_p;
    float repeat;
};

API Session * start_session(const char * path, int threads, int context,
                            const char * draft, int draft_limit) try {
    if (draft ? (draft_limit < 1 || draft_limit > 2) : draft_limit != 0) return nullptr;
    auto s = std::make_unique<Session>();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    s->model = llama_model_load_from_file(path, mp);
    if (!s->model) return nullptr;
    s->sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(s->sampler, llama_sampler_init_greedy());
    s->draft_limit = draft_limit;
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.n_batch = draft ? 512 : context;
    cp.n_ubatch = 128;
    cp.n_rs_seq = draft_limit;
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
                 int prefix, int * cached, int * proposed, int * accepted, const Sampling * params) try {
    using namespace std::chrono;
    auto ctx = s->ctx;
    if (n <= 0 || limit <= 0 || n + limit > llama_n_ctx(ctx) ||
        (!s->eagle && n > llama_n_batch(ctx))) return -1;
    auto e = s->eagle.get();
    // A completed turn leaves both models positioned immediately before EOG.
    // A shorter, edited or shifted history must restore the system checkpoint.
    auto prior = std::move(s->continuation);
    s->continuation.clear();
    const bool extend = !prior.empty() && prior.size() < n &&
        std::equal(prior.begin(), prior.end(), ids);
    if (!extend) {
        llama_memory_clear(llama_get_memory(ctx), false);
        if (e) llama_memory_clear(llama_get_memory(e->draft), false);
    }
    std::vector<llama_token> turn(ids, ids+n);
    llama_sampler_reset(s->sampler);
    auto vocab = llama_model_get_vocab(s->model);
    // The draft is always greedy. Only verified target tokens enter the
    // per-request penalty window, never a rejected speculative token.
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampled(nullptr, llama_sampler_free);
    auto target = s->sampler;
    if (params->temperature > 0) {
        sampled.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        target = sampled.get();
        llama_sampler_chain_add(target, llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), 64, params->repeat, 0, 0));
        llama_sampler_chain_add(target, llama_sampler_init_top_k(params->top_k));
        llama_sampler_chain_add(target, llama_sampler_init_top_p(params->top_p, 1));
        llama_sampler_chain_add(target, llama_sampler_init_min_p(params->min_p, 1));
        llama_sampler_chain_add(target, llama_sampler_init_temp(params->temperature));
        llama_sampler_chain_add(target, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        for (int i = std::max(0, n-64); i < n; ++i) llama_sampler_accept(target, ids[i]);
    }
    auto begin = steady_clock::now();
    if (prefix <= 0 || prefix >= n) return -4;
    if (extend) {
        *cached = prefix = static_cast<int>(prior.size());
    } else if (s->prefix.size() == prefix && std::equal(s->prefix.begin(), s->prefix.end(), ids)) {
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
    llama_token token = llama_sampler_sample(target, ctx, -1);
    *prefill_ms = duration<double, std::milli>(steady_clock::now()-begin).count();
    int pos = prefix+n, drafted = 0, matches = 0;
    llama_token batch[3];
    for (int i = 1; i <= limit; ++i) {
        if (llama_vocab_is_eog(vocab, token)) {
            if (i > 1) s->continuation = std::move(turn);
            *stopped = 1;
            return i;
        }
        char buf[1024];
        int len = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, false);
        if (len < 0) return -3;
        if (!emit(buf, len)) return 0;
        turn.push_back(token);
        if (i == limit) break;
        if (!e) {
            if (llama_decode(ctx, llama_batch_get_one(&token, 1))) return -2;
            token = llama_sampler_sample(target, ctx, -1);
            continue;
        }
        if (!drafted) {
            batch[0] = token;
            drafted = std::min(s->draft_limit, limit-i);
            matches = 0;
            e->propose(batch, drafted, pos, s->sampler);
            *proposed += drafted;
            e->evaluate(batch, drafted+1, pos, true);
        }
        // Each logit row predicts the next token, including one bonus row
        // when both proposals match. Never emit a draft prediction directly.
        token = llama_sampler_sample(target, ctx, matches);
        if (matches < drafted && token == batch[matches+1] && !llama_vocab_is_eog(vocab, token)) {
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
