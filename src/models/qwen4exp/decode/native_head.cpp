#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/safetensors_load.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/qwen4exp/safetensors_quant.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include "basalt/log.hpp"

namespace basalt::core {

NativeHead::~NativeHead() {
    if (i8p_) cudaFree(i8p_);
    if (vproxy_) cudaFree(vproxy_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
}

bool NativeHead::plan_form(const std::vector<std::string>& shards, const ModelFile& mf, Form& out, std::string& err) {
    out = Form{};
    if (const Json* rec = mf.meta().get("head_i8")) {   // the int8 rows, the head's only form
        const Json *in = rec->get("in"), *n = rec->get("out");
        if (in == nullptr || n == nullptr) {
            err = "native head: meta.head_i8 has no shape";
            return false;
        }
        out.weight_bytes = basalt::kernels::w8a8_plane_bytes((long long) n->u64(), (int) in->u64());
        out.n_out = (int64_t) n->u64();
        out.i8 = true;
        return true;
    }
    try {
        const basalt::GgufModel model(shards);
        const basalt::TensorInfo* tensor = model.find("output.weight");
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2) {
            err = "native head: expected a natively supported output.weight";
            return false;
        }
        const int n_in = (int) tensor->shape[0], n_out = (int) tensor->shape[1];
        out.weight_bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, n_in, n_out);
        out.n_out = n_out;
        out.type = (int) tensor->type;
        if (out.type == 14 && basalt::kernels::q6k_vhead_supported(n_in, n_out, 1))
            out.vproxy_bytes = basalt::kernels::q6k_vproxy_bytes(n_in, (int64_t) n_out);
        out.planes = out.type == 8 && basalt::kernels::q80p_supported(n_in, 1);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::load(const std::vector<std::string>& shards, const ModelFile& mf, int64_t n_in, int64_t n_out,
                      LoadPlan& reads, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) { err = "native head requires positive int32 dimensions and whole 256-value rows"; return false; }
    if (const SafetensorsDir* st_dir = mf.safetensors()) return load_safetensors(*st_dir, mf, n_in, n_out, reads, err);
    if (mf.meta().get("head_i8") != nullptr) return load_i8(mf, n_in, n_out, reads, err);
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const basalt::TensorInfo* tensor = model.find("output.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, basalt::kernels::native_q8_1_bytes((int) n_in, 1));
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        LoadItem it;   // read in the caller's pass; finish() rewrites the rows once they have landed
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + tensor->offset;
        it.bytes = bytes;
        it.dev = weights;
        it.device = dev;
        reads.add(it);
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        // the verify head's 2-bit copy (packed by finish(); without it the exact head runs), held now with the rows
        if (type_ == 14 && basalt::kernels::q6k_vhead_supported((int) n_in, (int) n_out, 1)) {
            if (cudaMalloc(&vproxy_, basalt::kernels::q6k_vproxy_bytes((int) n_in, n_out)) != cudaSuccess) vproxy_ = nullptr;
            cudaGetLastError();
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

NativeHead::Form NativeHead::form() const {
    Form f;
    f.weight_bytes = bytes_;
    f.vproxy_bytes = vproxy_ != nullptr ? basalt::kernels::q6k_vproxy_bytes(n_in_, (int64_t) n_out_) : 0;
    f.n_out = n_out_;
    f.type = type_;
    f.i8 = i8p_ != nullptr;
    f.planes = planes_planned();
    return f;
}

bool NativeHead::planes_planned() const { return loaded() && type_ == 8 && basalt::kernels::q80p_supported(n_in_, 1); }

bool NativeHead::load_i8(const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err) {
    const Json* rec = mf.meta().get("head_i8");
    const Json *in = rec->get("in"), *out = rec->get("out"), *so = rec->get("scales_offset");
    const FileRange r = mf.range("head_i8");
    if (in == nullptr || out == nullptr || so == nullptr || r.empty() || (int64_t) in->u64() != n_in ||
        (int64_t) out->u64() != n_out || !basalt::kernels::i8p_supported((int) n_in) || n_out % 128 != 0) {
        err = "native head: meta.head_i8 does not describe an int8 head of the canonical dimensions";
        return false;
    }
    n_in_ = (int) n_in;
    n_out_ = (int) n_out;
    bytes_ = basalt::kernels::w8a8_plane_bytes(n_out_, n_in_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes_) != cudaSuccess ||
        cudaMalloc(&scratch_, basalt::kernels::native_q8_1_bytes((int) n_in, 1)) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        cudaGetLastError();
        err = "native head: no room for the int8 head";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int file = reads.file(r.path);
    const uint64_t codes = (uint64_t) n_in_ * (uint64_t) n_out_;
    LoadItem c;
    c.file = file;
    c.off = r.offset;
    c.bytes = codes;
    c.dev = p;
    c.device = dev;
    reads.add(c);
    LoadItem sc = c;
    sc.off = r.offset + so->u64();
    sc.bytes = (uint64_t) n_out_ * 4;
    sc.dev = static_cast<uint8_t*>(p) + ((codes + 15) & ~15ull);
    reads.add(sc);
    i8p_ = p;
    return true;
}

bool NativeHead::load_safetensors(const SafetensorsDir& dir, const ModelFile& mf, int64_t n_in, int64_t n_out,
                                  LoadPlan& reads, std::string& err) {
    if (dir.metadata_only()) { err = "native head: metadata-only safetensors checkpoint has no shards"; return false; }
    std::string hf = "lm_head.weight";
    if (!dir.find_raw(hf)) {
        const Json* tie = dir.text_config().get("tie_word_embeddings") ? dir.text_config().get("tie_word_embeddings") : dir.config().get("tie_word_embeddings");
        if (tie && tie->type == Json::Type::Bool && tie->b) hf = dir.layer_prefix() + "embed_tokens.weight";
        else { err = "native head: missing lm_head.weight in safetensors checkpoint"; return false; }
    }
    int dev = 0; if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const auto run_chunk = [&dir, hf, n_in](int64_t r0, int64_t rn, bool i8, uint8_t* dst, float* sc_out, std::string& e) {
        const int st = (int) std::max<int64_t>(1, std::min<int64_t>(64, rn)), nc = (int) ((rn + st - 1) / st);
        const int nt = std::max(1, std::min({nc, 8, (int) std::max(1u, std::thread::hardware_concurrency())}));
        std::atomic<int> next{0}; std::atomic<bool> fail{false}; std::mutex mu;
        auto work = [&]() {
            models::qwen4exp::StShardCache cache(dir); std::vector<float> f32;
            for (;;) {
                const int ci = next.fetch_add(1, std::memory_order_relaxed);
                if (ci >= nc || fail.load(std::memory_order_acquire)) break;
                const int64_t lo = (int64_t) ci * st, cn = std::min<int64_t>(st, rn - lo);
                f32.resize((size_t) (cn * n_in)); std::string le;
                if (!models::qwen4exp::read_st_matrix_rows_f32(dir, cache, hf, n_in, r0 + lo, cn, f32.data(), le)) {
                    std::lock_guard<std::mutex> lk(mu); if (e.empty()) e = std::move(le); fail.store(true, std::memory_order_release); break;
                }
                if (i8) models::qwen4exp::quantize_i8_rows(f32.data(), (int) cn, (int) n_in, reinterpret_cast<int8_t*>(dst + lo * n_in), sc_out + lo);
                else models::qwen4exp::quantize_q8_0_rows(f32.data(), (int) cn, (int) n_in, dst + lo * (n_in / 32) * 34);
            }
        };
        if (nt <= 1) work(); else { std::vector<std::thread> th; for (int t = 0; t < nt; ++t) th.emplace_back(work); for (auto& t : th) t.join(); }
        return !fail.load(std::memory_order_acquire);
    };
    const bool use_i8 = mf.meta().get("head_i8") != nullptr;
    if (use_i8 && (!basalt::kernels::i8p_supported((int) n_in) || n_out % 128 != 0)) { err = "native head: head_i8 dimensions unsupported"; return false; }
    const uint64_t rb = use_i8 ? (uint64_t) n_in : (uint64_t) (n_in / 32) * 34ull;
    const uint64_t bytes = use_i8 ? basalt::kernels::w8a8_plane_bytes(n_out, (int) n_in) : rb * (uint64_t) n_out;
    void *buf = nullptr, *scr = nullptr;
    if (cudaMalloc(&buf, bytes) != cudaSuccess || cudaMalloc(&scr, basalt::kernels::native_q8_1_bytes((int) n_in, 1)) != cudaSuccess) {
        if (buf) cudaFree(buf);
        (void) cudaGetLastError(); err = "native head: no room for safetensors head"; return false;
    }
    auto sc = use_i8 ? std::make_shared<std::vector<float>>((size_t) n_out) : std::shared_ptr<std::vector<float>>();
    SafetensorsLoadBatch batch("qwen4exp-head");
    const int64_t step = std::max<int64_t>(1, (int64_t) (SafetensorsLoadBatch::kSlabBytes / rb));
    for (int64_t r0 = 0; r0 < n_out; r0 += step) {
        const int64_t rn = std::min<int64_t>(step, n_out - r0);
        batch.add_transform(static_cast<uint8_t*>(buf) + (uint64_t) r0 * rb, (uint64_t) rn * rb, dev,
                            [run_chunk, r0, rn, use_i8, sc](uint8_t* out, std::string& e) { return run_chunk(r0, rn, use_i8, out, sc ? sc->data() + r0 : nullptr, e); });
    }
    if (use_i8) batch.add_transform(static_cast<uint8_t*>(buf) + (((uint64_t) n_in * (uint64_t) n_out + 15ull) & ~15ull), (uint64_t) n_out * 4ull, dev,
                                    [sc](uint8_t* out, std::string&) { std::memcpy(out, sc->data(), sc->size() * 4u); return true; });
    batch.attach(reads);
    if (use_i8) i8p_ = buf; else { weights_ = buf; type_ = 8; }
    scratch_ = scr; bytes_ = bytes; n_in_ = (int) n_in; n_out_ = (int) n_out;
    return true;
}

bool NativeHead::finish(std::string& err) {
    if (!loaded()) return true;
    if (i8p_ != nullptr) {   // the int8 rows as bit planes, in place: every kernel of this head reads them
        basalt::kernels::i8p_pack(i8p_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the int8 head's bit planes failed";
            return false;
        }
    }
    // a Q8_0 head in bit planes, rewritten in place: the same bytes per row, read by every kernel of this head
    if (planes_planned()) {
        basalt::kernels::q80p_pack(weights_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the bit planes failed";
            return false;
        }
        planes_ = true;
    }
    if (vproxy_ != nullptr) {   // packed once from the landed rows
        basalt::kernels::q6k_vproxy_pack(weights_, n_in_, n_out_, vproxy_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(vproxy_);
            vproxy_ = nullptr;
        }
        cudaGetLastError();
    }
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (i8p_ != nullptr) {   // W8A8 on the int8 head's planes (the activations rounded once, from the floats)
            basalt::kernels::w8a8_quantize(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::i8p_head(i8p_, n_in_, n_out_, scratch_, 1, logits, stream);
        } else if (type_ == 13) {
            basalt::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else if (planes_) {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::q80p_mmvq(weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (hot_) cudaFree(hot_);
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::finish_embed_load(const LoadItem& it_in, int type, size_t row, int64_t n_embd, int64_t n_vocab,
                                    LoadPlan& reads, std::string& err) {
    LoadItem it = it_in;
    row_ = row; bytes_ = it.bytes;
    if (cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError(); host_ = nullptr; void* d = nullptr;
        if (cudaMalloc(&d, bytes_) != cudaSuccess) { cudaGetLastError(); err = "native embedding: cannot pin or place in VRAM"; return false; }
        it.dev = d; cudaGetDevice(&it.device); reads.add(it);
        basalt::log::warn("basalt", "native embedding: cannot pin %llu MiB, kept in VRAM instead", (unsigned long long) (bytes_ >> 20));
        dev_ = d;
    } else {
        it.host = (uint8_t*) host_; reads.add(it); void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) { err = "native embedding: no device alias for the mapped table"; return false; }
        dev_ = d;
        const int64_t n_hot = kHotRows < n_vocab ? kHotRows : n_vocab;
        if (cudaMalloc(&hot_, (size_t) n_hot * row_) == cudaSuccess) {
            n_hot_ = n_hot; cudaGetDevice(&hot_device_);
            LoadItem hot; hot.from = (const uint8_t*) host_; hot.bytes = (uint64_t) n_hot * row_; hot.dev = hot_; hot.device = hot_device_; hot.count = 0;
            reads.add(hot);
        } else { if (hot_) cudaFree(hot_); hot_ = nullptr; cudaGetLastError(); }
    }
    type_ = type; n_embd_ = n_embd; n_vocab_ = n_vocab; return true;
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err) {
    try {
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const basalt::TensorInfo* t = model.find("token_embd.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !basalt::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        const size_t row = basalt::kernels::iq_row_bytes((int) t->type, n_embd);
        const uint64_t bytes = (uint64_t) row * (uint64_t) n_vocab;
        if (!model.in_bounds(*t, at) || basalt::tensor_payload_bytes(*t) != bytes) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes) +
                  " B (" + gguf.path() + ")";
            return false;
        }
        LoadItem it;
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + t->offset;
        it.bytes = bytes;
        return finish_embed_load(it, (int) t->type, row, n_embd, n_vocab, reads, err);
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

bool NativeEmbed::load_safetensors(const SafetensorsDir& dir, const std::string& hf_name, int64_t n_embd,
                                   int64_t n_vocab, LoadPlan& reads, std::string& err) {
    if (dir.metadata_only()) { err = "native embedding: metadata-only safetensors checkpoint has no shards"; return false; }
    const ShardTensor* t = dir.find_raw(hf_name);
    if (!t || t->dtype != StDtype::BF16 || t->shape.size() != 2 || (int64_t) t->shape[0] != n_vocab ||
        (int64_t) t->shape[1] != n_embd || n_embd % 256 != 0 || t->shard_idx < 0 ||
        (size_t) t->shard_idx >= dir.shard_paths().size()) { err = "native embedding: invalid or missing BF16 " + hf_name; return false; }
    const size_t row = (size_t) n_embd * 2u; const uint64_t bytes = (uint64_t) row * (uint64_t) n_vocab; uint64_t fsz = 0;
    const std::string& spath = dir.shard_paths()[(size_t) t->shard_idx];
    if (t->nbytes != bytes || !platform::file_size(spath, fsz) || t->data_offset > fsz || bytes > fsz - t->data_offset) {
        err = "native embedding: truncated BF16 payload for " + hf_name; return false;
    }
    LoadItem it; it.file = reads.file(spath); it.off = t->data_offset; it.bytes = bytes;
    return finish_embed_load(it, /*BF16=*/30, row, n_embd, n_vocab, reads, err);
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const bool hot = dev == hot_device_;
    basalt::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream, hot ? hot_ : nullptr,
                                   hot ? n_hot_ : 0);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint8_t* table = (const uint8_t*) (token < n_hot_ && dev == hot_device_ ? hot_ : dev_);
    basalt::kernels::iq_dequant_f32(type_, table + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace basalt::core
