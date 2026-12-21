// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* oot_claim_stubs.cpp -- host ABI stubs exported by claim tests so dlopen(RTLD_NOW) loads
 * architecture plugins out-of-tree without linking rad_core. */
#include "arch_fakes.h"

extern "C" RadBuilder* oot_claim_builder_new(void) {
    return new RadBuilder();
}

extern "C" void oot_claim_builder_free(RadBuilder* b) {
    delete b;
}
