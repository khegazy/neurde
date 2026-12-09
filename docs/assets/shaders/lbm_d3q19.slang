// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The D3Q19 entry points of the lattice Boltzmann step (see ``common_lbm.slang``).

import common;
import common_lattice;
import common_lbm;

[shader("compute")]
[numthreads(8, 8, 4)]
void init_state(uint3 id : SV_DispatchThreadID)
{
    init_impl<D3Q19>(id);
}

[shader("compute")]
[numthreads(8, 8, 4)]
void lbm_step(uint3 id : SV_DispatchThreadID)
{
    step_impl<D3Q19>(id);
}
