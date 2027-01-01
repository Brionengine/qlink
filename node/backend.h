#pragma once
#include "sweep.h"
#include <cstdio>
#include <string>
std::string backend_name();
// e: n runs x (d-1) helpers, alarm at time t in bit t.  out: log odds that the first data qubit reads right; negative means it flipped.
bool backend_decode(const sweep::Odds &o, int d, int R, uint32_t n, const uint16_t *e, float *out);
