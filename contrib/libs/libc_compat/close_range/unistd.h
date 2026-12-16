#pragma once

#include_next <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

int close_range(unsigned first, unsigned last, int flags);

#ifdef __cplusplus
} // extern "C"
#endif
