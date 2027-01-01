#pragma once

#include "init.h"

/// Creates a connected socket pair. With cloexec, both endpoints are non-inheritable on return.
/// Some platforms set this flag after socket creation. On failure to set it, both sockets
/// are closed and the output descriptors are set to INVALID_SOCKET.
int SocketPair(SOCKET socks[2], bool overlapped, bool cloexec = false);

static inline int SocketPair(SOCKET socks[2]) {
    return SocketPair(socks, false, false);
}
