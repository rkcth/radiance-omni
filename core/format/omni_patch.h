/* omni_patch.h -- < 1 MB .omnipatch v1 delta updater (diff, inspect, patch, recover).
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 *
 * Transfers tiny deltas for trailing .hats / CONFIG / NPACK / NSOCK / MANIFEST sections while
 * leaving multi-GB WEIGHTS at offset 0x1000 untouched. Enforces lock-first single-pass
 * cryptographic verification and power-cut-safe atomic `.omnipatch-rollback` journaling.
 */
#pragma once

#include "../../abi/omni_patch_format.h"
#include "../rad_internal.h"
#include "../util/json.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

struct OmniPatchDiffOptions {
    std::string old_omni_path;
    std::string new_omni_path;
    std::string out_patch_path;
    std::string min_engine_semver;       /* required, e.g. "3.2.0" */
    bool        wildcard_source = false; /* false = EXACT_SOURCE_DIR (default) */
};

struct OmniPatchInspectResult {
    OmniPatchHeader          header{};
    OmniPatchFooter          footer{};
    Json                     manifest;
    std::vector<OmniPatchOp> ops;
    uint64_t                 file_size = 0;
    Json                     json_view;
};

struct OmniPatchApplyOptions {
    std::string target_omni_path;
    std::string patch_path;
    std::string out_omni_path;           /* empty = Mode A in-place journaled; non-empty = Mode B copy */
    bool        force              = false;
    bool        dry_run            = false;
    bool        fast_weights_check = false;
    bool        allow_downgrade    = false;
    std::string engine_semver_override;  /* empty = RAD_OMNI_ENGINE_SEMVER */
};

struct OmniPatchApplyResult {
    bool        already_patched = false;
    bool        dry_run         = false;
    uint32_t    old_artifact_version = 0;
    uint32_t    new_artifact_version = 0;
    std::string final_path;
    std::string final_directory_sha256;
    std::string final_whole_file_sha256;
    uint64_t    final_file_size = 0;
    uint64_t    patch_bytes     = 0;
};

struct OmniPatchRecoverResult {
    enum class Action {
        NoneNeeded,
        CompletedTargetFinalized,
        UntouchedOriginalCleaned,
        RolledBackToOriginal,
        StaleTempCleaned,
    };
    Action      action = Action::NoneNeeded;
    std::string detail;
};

/* Generate a verified canonical .omnipatch delta from `old_omni_path` -> `new_omni_path`.
 * Performs an in-memory canonical Merkle self-assertion guaranteeing byte-exact reconstruction. */
int omni_patch_diff(const OmniPatchDiffOptions& opts, std::string* err = nullptr);

/* Validate and inspect an .omnipatch v1 file without touching any .omni container. */
int omni_patch_inspect(const std::string& patch_path, OmniPatchInspectResult* out,
                       std::string* err = nullptr);

/* Apply an .omnipatch v1 delta to an .omni v1.0 container (Mode A in-place journaled or Mode B
 * out-of-place atomic copy). Always performs mandatory post-patch verification before committing. */
int omni_patch_apply(const OmniPatchApplyOptions& opts, OmniPatchApplyResult* out = nullptr,
                     std::string* err = nullptr);

/* Recover an .omni container from an interrupted .omnipatch transaction journal. */
int omni_patch_recover(const std::string& target_omni_path, OmniPatchRecoverResult* out = nullptr,
                       std::string* err = nullptr);

/* Test-only fault-injection hook for deterministic crash-recovery verification under ASan/UBSan. */
enum class OmniPatchFaultPoint {
    None = 0,
    AfterJournalTmpWrite,
    AfterJournalRename,
    AfterTailWrite,
    AfterHeaderWrite,
    BeforeJournalUnlink,
};
void omni_patch_set_fault_injection(OmniPatchFaultPoint fp);

const char* omni_patch_op_kind_name(uint32_t op_kind);

}  /* namespace rad */
