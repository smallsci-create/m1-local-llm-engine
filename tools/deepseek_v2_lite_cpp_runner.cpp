// Standalone C++17 CPU runner for real DeepSeek-V2-Lite 4-bit verification.
// Uses zero-copy mmap Q4_G64 weights via e2e_mla_moe_model.hpp (never expands 16B to FP32).
#include "e2e_mla_moe_model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static uint64_t read_proc_kb(const char* key) {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    const size_t klen = std::strlen(key);
    while (std::getline(ifs, line)) {
        if (line.compare(0, klen, key) == 0) {
            const char* p = line.c_str() + klen;
            while (*p == ' ' || *p == '\t') ++p;
            return static_cast<uint64_t>(std::strtoull(p, nullptr, 10));
        }
    }
    return 0u;
}

static void check_mem_guard(uint64_t limit_kb, const char* tag) {
    const uint64_t rss_kb = read_proc_kb("VmRSS:");
    if (rss_kb > limit_kb) {
        std::fprintf(stderr, "ABORT: VmRSS=%llu kB exceeded guard limit %llu kB at %s\n",
                     static_cast<unsigned long long>(rss_kb),
                     static_cast<unsigned long long>(limit_kb), tag);
        std::exit(2);
    }
}

static bool write_bin_f32(const std::string& path, const float* data, size_t count) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
    return static_cast<bool>(ofs);
}

static void write_experts_json_obj(std::ofstream& jf,
                                   const a7::MlaMoeStepTrace& tr,
                                   uint32_t num_layers,
                                   const char* indent) {
    jf << "{\n";
    bool first_l = true;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        if (l >= tr.layer_expert_ids.size() || tr.layer_expert_ids[l].empty()) continue;
        if (!first_l) jf << ",\n";
        first_l = false;
        jf << indent << "  \"" << l << "\": {\"ids\": [";
        for (size_t j = 0; j < tr.layer_expert_ids[l].size(); ++j) {
            if (j) jf << ", ";
            jf << tr.layer_expert_ids[l][j];
        }
        jf << "], \"weights\": [";
        for (size_t j = 0; j < tr.layer_expert_weights[l].size(); ++j) {
            if (j) jf << ", ";
            jf << tr.layer_expert_weights[l][j];
        }
        jf << "]}";
    }
    jf << "\n" << indent << "}";
}

int main(int argc, char** argv) {
    std::string ckpt_dir;
    std::string out_dir;
    std::string tokens_csv;
    uint32_t max_new_tokens = 0u;
    uint32_t max_seq = 256u;
    uint64_t rss_limit_kb = 11ull * 1024ull * 1024ull; // 11 GiB hard guard (< 13 GiB avail)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--checkpoint" && i + 1 < argc) ckpt_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--max-new-tokens" && i + 1 < argc) max_new_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--max-seq" && i + 1 < argc) max_seq = static_cast<uint32_t>(std::stoul(argv[++i]));
    }
    if (ckpt_dir.empty() || out_dir.empty() || tokens_csv.empty()) {
        std::fprintf(stderr, "Usage: %s --checkpoint DIR --out-dir DIR --tokens ID,ID,... [--max-new-tokens N] [--max-seq M]\n", argv[0]);
        return 1;
    }

    std::vector<uint32_t> prompt_tokens;
    {
        std::stringstream ss(tokens_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) prompt_tokens.push_back(static_cast<uint32_t>(std::stoul(item)));
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    a7::MlaMoeModel model;
    std::string err;
    if (!a7::load_mla_moe_from_safetensors(ckpt_dir, model, err, max_seq, /*use_mmap=*/true)) {
        std::fprintf(stderr, "LOAD FAILED: %s\n", err.c_str());
        return 1;
    }
    auto t_load = std::chrono::steady_clock::now();
    const double load_sec = std::chrono::duration<double>(t_load - t0).count();
    check_mem_guard(rss_limit_kb, "after_load");

    std::fprintf(stderr, "[cpp] loaded in %.3fs | mmap_shards=%zu | yarn=%d attn_scale=%.9f | VmRSS=%.1f MiB VmHWM=%.1f MiB\n",
                 load_sec, model.mmap_shards.size(), model.cfg.use_yarn_rope ? 1 : 0,
                 model.cfg.effective_attn_scale(),
                 read_proc_kb("VmRSS:") / 1024.0, read_proc_kb("VmHWM:") / 1024.0);

    model.reset_cache();
    std::vector<float> logits;
    a7::MlaMoeStepTrace step0_trace;

    auto t_prefill0 = std::chrono::steady_clock::now();
    uint32_t pos = 0u;
    for (size_t i = 0u; i < prompt_tokens.size(); ++i) {
        const bool is_last = (i + 1u == prompt_tokens.size());
        model.forward_token(prompt_tokens[i], pos, logits, /*use_explicit_mla_ref=*/false,
                            is_last ? &step0_trace : nullptr, /*compute_logits=*/is_last);
        ++pos;
        check_mem_guard(rss_limit_kb, "prefill");
    }
    auto t_prefill1 = std::chrono::steady_clock::now();
    const double prefill_sec = std::chrono::duration<double>(t_prefill1 - t_prefill0).count();

    // Capture step0_argmax BEFORE decode loop overwrites logits!
    const uint32_t step0_argmax = model.argmax_token(logits);

    // Save step-0 traces
    write_bin_f32(out_dir + "/cpp_embed_hidden.bin", step0_trace.embed_hidden.data(), step0_trace.embed_hidden.size());
    {
        std::vector<float> flat;
        flat.reserve(static_cast<size_t>(model.cfg.num_hidden_layers) * model.cfg.hidden_size);
        for (uint32_t l = 0u; l < model.cfg.num_hidden_layers; ++l) {
            flat.insert(flat.end(), step0_trace.layer_hidden[l].begin(), step0_trace.layer_hidden[l].end());
        }
        write_bin_f32(out_dir + "/cpp_layer_hidden.bin", flat.data(), flat.size());
    }
    write_bin_f32(out_dir + "/cpp_final_norm_hidden.bin", step0_trace.final_norm_hidden.data(), step0_trace.final_norm_hidden.size());
    write_bin_f32(out_dir + "/cpp_step0_logits.bin", logits.data(), logits.size());

    // Greedy decode (if max_new_tokens > 0), logging per-step logits + per-step per-layer expert IDs
    std::vector<uint32_t> gen_tokens;
    std::vector<a7::MlaMoeStepTrace> all_step_traces;
    std::ofstream all_logits_ofs;
    if (max_new_tokens > 0u) {
        all_logits_ofs.open(out_dir + "/cpp_all_step_logits.bin", std::ios::binary);
    }

    auto t_dec0 = std::chrono::steady_clock::now();
    if (max_new_tokens > 0u) {
        uint32_t next_tok = step0_argmax;
        gen_tokens.push_back(next_tok);
        all_logits_ofs.write(reinterpret_cast<const char*>(logits.data()),
                             static_cast<std::streamsize>(logits.size() * sizeof(float)));
        // Store compact trace (expert IDs/weights only) for step 0
        a7::MlaMoeStepTrace tr0_compact;
        tr0_compact.layer_expert_ids = step0_trace.layer_expert_ids;
        tr0_compact.layer_expert_weights = step0_trace.layer_expert_weights;
        all_step_traces.push_back(std::move(tr0_compact));

        for (uint32_t s = 1u; s < max_new_tokens; ++s) {
            auto ts0 = std::chrono::steady_clock::now();
            a7::MlaMoeStepTrace step_tr;
            model.forward_token(next_tok, pos, logits, /*use_explicit_mla_ref=*/false, &step_tr, /*compute_logits=*/true);
            ++pos;
            next_tok = model.argmax_token(logits);
            auto ts1 = std::chrono::steady_clock::now();
            gen_tokens.push_back(next_tok);
            all_logits_ofs.write(reinterpret_cast<const char*>(logits.data()),
                                 static_cast<std::streamsize>(logits.size() * sizeof(float)));
            a7::MlaMoeStepTrace tr_compact;
            tr_compact.layer_expert_ids = std::move(step_tr.layer_expert_ids);
            tr_compact.layer_expert_weights = std::move(step_tr.layer_expert_weights);
            all_step_traces.push_back(std::move(tr_compact));

            const double dt = std::chrono::duration<double>(ts1 - ts0).count();
            check_mem_guard(rss_limit_kb, "decode");
            if ((s % 4u) == 0u || s + 1u == max_new_tokens) {
                std::fprintf(stderr, "[cpp] decode step %u/%u tok=%u dt=%.2fs VmRSS=%.1f MiB VmHWM=%.1f MiB\n",
                             s + 1u, max_new_tokens, next_tok, dt,
                             read_proc_kb("VmRSS:") / 1024.0, read_proc_kb("VmHWM:") / 1024.0);
            }
        }
    }
    if (all_logits_ofs.is_open()) all_logits_ofs.close();
    auto t_dec1 = std::chrono::steady_clock::now();
    const double decode_sec = std::chrono::duration<double>(t_dec1 - t_dec0).count();

    const uint64_t final_rss_kb = read_proc_kb("VmRSS:");
    const uint64_t peak_hwm_kb  = read_proc_kb("VmHWM:");

    // Write JSON summary
    std::ofstream jf(out_dir + "/cpp_result.json");
    jf << "{\n";
    jf << "  \"load_sec\": " << load_sec << ",\n";
    jf << "  \"prefill_sec\": " << prefill_sec << ",\n";
    jf << "  \"decode_sec\": " << decode_sec << ",\n";
    jf << "  \"vm_rss_kb\": " << final_rss_kb << ",\n";
    jf << "  \"vm_hwm_kb\": " << peak_hwm_kb << ",\n";
    jf << "  \"attn_scale\": " << model.cfg.effective_attn_scale() << ",\n";
    jf << "  \"use_yarn_rope\": " << (model.cfg.use_yarn_rope ? "true" : "false") << ",\n";
    jf << "  \"step0_argmax\": " << step0_argmax << ",\n";
    jf << "  \"generated_tokens\": [";
    for (size_t i = 0; i < gen_tokens.size(); ++i) {
        if (i) jf << ", ";
        jf << gen_tokens[i];
    }
    jf << "],\n";
    jf << "  \"step0_experts\": ";
    write_experts_json_obj(jf, step0_trace, model.cfg.num_hidden_layers, "  ");
    jf << ",\n";
    jf << "  \"step_experts\": [\n";
    for (size_t s = 0; s < all_step_traces.size(); ++s) {
        if (s) jf << ",\n";
        jf << "    ";
        write_experts_json_obj(jf, all_step_traces[s], model.cfg.num_hidden_layers, "    ");
    }
    jf << "\n  ]\n";
    jf << "}\n";
    jf.close();

    std::fprintf(stderr, "[cpp] DONE prefill=%.2fs decode=%.2fs peak_VmHWM=%.1f MiB step0_argmax=%u\n",
                 prefill_sec, decode_sec, peak_hwm_kb / 1024.0, step0_argmax);
    return 0;
}
