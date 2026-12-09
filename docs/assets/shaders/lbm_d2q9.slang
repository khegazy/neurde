// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The D2Q9 entry points of the lattice Boltzmann step (see ``common_lbm.slang``).

import common;
import common_lattice;
import common_lbm;

[shader("compute")]
[numthreads(16, 16, 1)]
void init_state(uint3 id : SV_DispatchThreadID)
{
    init_impl<D2Q9>(id);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void lbm_step(uint3 id : SV_DispatchThreadID)
{
    step_impl<D2Q9>(id);
}
