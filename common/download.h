#pragma once

#include "hf-cache.h"

#include <string>
#include <utility>
#include <vector>

// Minimal port of llama.cpp's downloader (common/download.{h,cpp}), limited to
// the functionality needed for the -hf command line option.

// split HF repo with tag into <repo, tag>, for example:
// - "ggml-org/models:F16" -> <"ggml-org/models", "F16">
// tag is optional and can be empty
std::pair<std::string, std::string> common_download_split_repo_tag(const std::string & hf_repo_with_tag);

// returns the token only if url is served by the model endpoint (see
// common_get_model_endpoint): HF credentials must not leak to other hosts.
// an empty token stays empty
std::string common_hf_token_for_url(const std::string & token, const std::string & url);

// download single file from url to local path
// returns status code or -1 on error
// skip_etag: if true, don't read/write .etag files (for HF cache where filename is the hash)
// lock_path: lock file used to serialize downloads of the same file; when empty, "<path>.lock" is used
// alt_path: additional path treated as present in cache (see cache_hit in download.cpp)
int common_download_file_single(const std::string & url,
                                const std::string & path,
                                const std::string & bearer_token = "",
                                bool skip_etag = false,
                                const std::string & lock_path = "",
                                const std::string & alt_path = "");

// a single file to download, typically resolved from a hf_cache::hf_file
struct common_download_file_task {
    std::string url;
    std::string local_path;
    std::string lock_path; // empty => "<path>.lock"
    std::string alt_path;  // HF snapshot path, also treated as cached (the blob may be moved there)

    common_download_file_task() = default;
    explicit common_download_file_task(const hf_cache::hf_file & f)
        : url(f.url), local_path(f.local_path),
          lock_path(hf_cache::get_lock_path(f.repo_id, f.oid)), alt_path(f.final_path) {}
};

// download the given files in parallel, throws on failure
void common_download_files(const std::vector<common_download_file_task> & tasks,
                           const std::string & bearer_token = "",
                           bool skip_etag = true);

struct common_hf_download_spec {
    bool mtp    = false; // also download the mtp-* sidecar, if available
    bool dflash = false; // also download the dflash-* sidecar, if available
    bool dspark = false; // also download the dspark-* sidecar, if available
};

struct common_hf_download_result {
    std::string model_path;  // local path of the model (first split, if sharded)
    std::string mmproj_path; // local path of the mmproj file, empty if none found
    std::string mtp_path;    // local path of the mtp-* sidecar, empty if none found
    std::string dflash_path; // local path of the dflash-* sidecar, empty if none found
    std::string dspark_path; // local path of the dspark-* sidecar, empty if none found
};

// resolve and download the model (and optionally the mmproj sibling) from a HF
// repo into the HuggingFace hub cache, reusing cached files when available
// hf_repo format: <user>/<model>[:quant]
// hf_file: exact file within the repo (overrides the :quant tag, may be empty)
// hf_token: HF access token, may be empty
// download_spec: speculative sidecar files to download when available
// sidecar_overrides_model: when a requested sidecar is found, skip the model
//                          download (draft repos resolve to the sidecar)
// throws std::runtime_error on failure
common_hf_download_result common_download_hf_model(
        const std::string & hf_repo,
        const std::string & hf_file,
        const std::string & hf_token,
        bool download_mmproj,
        const common_hf_download_spec & download_spec = {},
        bool sidecar_overrides_model = false);