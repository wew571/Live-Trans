// Single sequence, b13024 EAGLE3. All token decisions belong to the target.
#include <atomic>
#include <stdexcept>

struct Aborted {};

struct EagleCheckpoint {
    std::vector<uint8_t> snapshot;
    std::vector<float> saved;

    void clear() {
        snapshot.clear();
        saved.clear();
    }
};

struct Eagle {
    llama_context * target = nullptr;
    llama_model * model = nullptr;
    llama_context * draft = nullptr;
    llama_batch_ext * tb = nullptr;
    llama_batch_ext * db = nullptr;
    const int32_t * layers = nullptr;
    const std::atomic<bool> * abort_flag = nullptr;
    int width = 0, hidden = 0, depth = 0;
    std::vector<float> pending;
    EagleCheckpoint sys_ckpt, branch_ckpt;

    ~Eagle() {
        if (db) llama_batch_ext_free(db);
        if (tb) llama_batch_ext_free(tb);
        if (draft) llama_free(draft);
        if (model) llama_model_free(model);
    }

    static void check(bool ok) {
        if (!ok) throw std::runtime_error("EAGLE3 operation failed");
    }

    void check_abort() const {
        if (abort_flag && abort_flag->load(std::memory_order_acquire)) throw Aborted{};
    }

    void check_process(int32_t rc) const {
        if (rc == 2) throw Aborted{};
        check_abort();
        check(rc == 0);
    }

    void init(llama_context * ctx, const char * path, llama_model_params mp, llama_context_params cp,
              const std::atomic<bool> * abort = nullptr) {
        target = ctx;
        abort_flag = abort;
        model = llama_model_load_from_file(path, mp);
        check(model && llama_model_target_layer_ids_n(model) == 3);
        cp.ctx_other = target;
        cp.n_rs_seq = 0;
        cp.n_ctx = llama_n_ctx(target);
        draft = llama_init_from_model(model, cp);
        check(draft != nullptr);
        width = llama_model_n_embd(llama_get_model(target));
        depth = llama_model_n_layer(llama_get_model(target));
        hidden = llama_model_n_embd(model);
        layers = llama_model_target_layer_ids(model);
        for (int k = 0; k < 3; ++k) {
            check(layers[k] >= 0 && layers[k] <= depth);
            if (layers[k] == depth) llama_set_embeddings_nextn(target, true, false);
            else llama_set_embeddings_layer_inp(target, layers[k], true);
        }
        llama_set_embeddings_nextn(draft, true, true);
        tb = llama_batch_ext_init(target);
        db = llama_batch_ext_init(draft);
        check(tb && db);
    }

    static void add(llama_batch_ext * b, llama_token token, int pos, bool output,
                    const float * data = nullptr, size_t size = 0) {
        int i = token == LLAMA_TOKEN_NULL ? llama_batch_ext_add_embd(b, 0, {data, 1, size})
                                          : llama_batch_ext_add_token(b, 0, token);
        check(i >= 0 && llama_batch_ext_set_pos(b, i, &pos));
        if (data && token != LLAMA_TOKEN_NULL)
            check(llama_batch_ext_set_embd_token(b, i, {data, 1, size}));
        check(llama_batch_ext_set_output_logits(b, i, output));
    }

    void evaluate(const llama_token * ids, int n, int pos, bool verify) {
        check_abort();
        llama_batch_ext_clear(tb);
        for (int i = 0; i < n; ++i) add(tb, ids[i], pos+i, verify || i == n-1);
        check_process(llama_process(target, LLAMA_PROCESS_TYPE_DECODE, tb));
    }

    // The draft cache lags by one position. Pair each target feature at p
    // with the verified token at p+1 and retain the last feature for later.
    void sync(const llama_token * ids, int n, int pos) {
        check_abort();
        size_t stride = 3 * width;
        std::vector<float> features(n * stride);
        for (int k = 0; k < 3; ++k) {
            auto layer = layers[k] == depth ? llama_get_embeddings_nextn(target)
                                             : llama_get_embeddings_layer_inp(target, layers[k]);
            check(layer != nullptr);
            for (int i = 0; i < n; ++i)
                std::copy_n(layer + i*width, width, features.data() + i*stride + k*width);
        }
        llama_batch_ext_clear(db);
        int base = llama_memory_seq_pos_max(llama_get_memory(draft), 0) + 1;
        for (int i = 0; i < n; ++i)
            add(db, LLAMA_TOKEN_NULL, base+i, true, features.data() + i*stride, stride);
        check_process(llama_process(draft, LLAMA_PROCESS_TYPE_ENCODE, db));
        auto g = llama_get_embeddings_nextn(draft);
        check(g != nullptr);
        std::vector<float> rows(g, g + n*hidden);
        llama_batch_ext_clear(db);
        if (pos) add(db, ids[0], pos-1, false, pending.data(), hidden);
        for (int i = 1; i < n; ++i)
            add(db, ids[i], pos+i-1, false, rows.data() + (i-1)*hidden, hidden);
        if (pos || n > 1) check_process(llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, db));
        pending.assign(rows.end()-hidden, rows.end());
    }

    void feed(const llama_token * ids, int n, int pos) {
        while (n > 0) {
            check_abort();
            int take = std::min(n, 128);
            evaluate(ids, take, pos, false);
            sync(ids, take, pos);
            ids += take;
            pos += take;
            n -= take;
        }
    }

    void save_state(EagleCheckpoint & ckpt) {
        ckpt.snapshot.resize(llama_state_seq_get_size(draft, 0));
        check(!ckpt.snapshot.empty() &&
              llama_state_seq_get_data(draft, ckpt.snapshot.data(), ckpt.snapshot.size(), 0) == ckpt.snapshot.size());
        ckpt.saved = pending;
    }

    void load_state(const EagleCheckpoint & ckpt) {
        check(!ckpt.snapshot.empty() &&
              llama_state_seq_set_data(draft, ckpt.snapshot.data(), ckpt.snapshot.size(), 0) == ckpt.snapshot.size());
        pending = ckpt.saved;
    }

    void propose(llama_token * ids, int n, int pos, llama_sampler * greedy) {
        auto feature = pending;
        for (int i = 0; i < n; ++i) {
            check_abort();
            llama_batch_ext_clear(db);
            add(db, ids[i], pos-1+i, true, feature.data(), hidden);
            check_process(llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, db));
            ids[i+1] = llama_sampler_sample(greedy, draft, -1);
            if (i+1 < n) {
                auto g = llama_get_embeddings_nextn_ith(draft, -1);
                check(g != nullptr);
                feature.assign(g, g+hidden);
            }
        }
        check(llama_memory_seq_rm(llama_get_memory(draft), 0, pos-1, -1));
    }
};
