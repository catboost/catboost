#define _GNU_SOURCE 1
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/unistd.h>

int close_range(unsigned first, unsigned last, int flags)
{
    return syscall(__NR_close_range, first, last, flags);
}
