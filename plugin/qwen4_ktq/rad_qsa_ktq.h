// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* rad_qsa_ktq.h -- thin OOT wrapper around QsaIndexer.
 *
 * QsaIndexer natively declares and issues fused `qsa_work_bkey_tail`. This wrapper preserves
 * the `KTQ_FUSE_QSA_WPT=0` A/B toggle to benchmark fused vs unfused
 * (`qsa_work` + `qsa_block_key` + `qsa_tail_store`).
 */
#ifndef RAD_QSA_KTQ_H
#define RAD_QSA_KTQ_H

#include "rad_qsa.h"
#include "ktq_fuse.h"

namespace qwen4exp_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct QsaIndexerKTQ : QsaIndexer {
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Config& cfg,
                const Wire& wire, const ActQ& in, rad_kvgroup* bk) {
        RAD_ARCH_TRY(QsaIndexer::declare(b, nm, geom, l, cfg, wire, in, bk));
        if (!ktq_fuse_env_on("KTQ_FUSE_QSA_WPT", KTQ_FUSE_QSA_WPT))
            op_wpt = 0;
        return RAD_OK;
    }
};

}  /* namespace qwen4exp_ktq */

#endif /* RAD_QSA_KTQ_H */
