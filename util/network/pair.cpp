#include "pair.h"

int SocketPair(SOCKET socks[2], bool overlapped, bool cloexec) {
#if !defined(_linux_)
    const auto closePair = [socks] {
        for (int i = 0; i < 2; ++i) {
            SOCKET& socket = socks[i];
            if (socket != INVALID_SOCKET) {
                closesocket(socket);
                socket = INVALID_SOCKET;
            }
        }
    };
#endif

#if defined(_win_)
    struct sockaddr_in addr;
    int addrlen = sizeof(addr);
    DWORD flags = (overlapped ? WSA_FLAG_OVERLAPPED : 0) | (cloexec ? WSA_FLAG_NO_HANDLE_INHERIT : 0);

    if (socks == 0) {
        WSASetLastError(WSAEINVAL);

        return SOCKET_ERROR;
    }

    socks[0] = INVALID_SOCKET;
    socks[1] = INVALID_SOCKET;

    // accept inherits the listening socket's overlapped mode.
    const SOCKET listener = cloexec ? WSASocket(AF_INET, SOCK_STREAM, 0, nullptr, 0, flags) : socket(AF_INET, SOCK_STREAM, 0);
    if (listener == INVALID_SOCKET) {
        return SOCKET_ERROR;
    }

    const auto fail = [&](int error) {
        closesocket(listener);
        closePair();
        WSASetLastError(error);
        return SOCKET_ERROR;
    };

    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(0x7f000001);
    addr.sin_port = 0;

    if (bind(listener, (const struct sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        return fail(WSAGetLastError());
    }

    if (getsockname(listener, (struct sockaddr*)&addr, &addrlen) == SOCKET_ERROR) {
        return fail(WSAGetLastError());
    }

    do {
        if (listen(listener, 1) == SOCKET_ERROR) {
            break;
        }

        if ((socks[0] = WSASocket(AF_INET, SOCK_STREAM, 0, nullptr, 0, flags)) == INVALID_SOCKET) {
            break;
        }

        if (connect(socks[0], (const struct sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            break;
        }

        if ((socks[1] = accept(listener, nullptr, nullptr)) == INVALID_SOCKET) {
            break;
        }

        // Some Winsock implementations give the accepted handle its own inheritance flag.
        if (cloexec && !SetHandleInformation(reinterpret_cast<HANDLE>(socks[1]), HANDLE_FLAG_INHERIT, 0)) {
            return fail(static_cast<int>(GetLastError()));
        }

        closesocket(listener);

        return 0;
    } while (0);

    return fail(WSAGetLastError());
#else
    (void)overlapped;

    #if defined(_linux_)
    return socketpair(AF_LOCAL, SOCK_STREAM | (cloexec ? SOCK_CLOEXEC : 0), 0, socks);
    #else
    const int result = socketpair(AF_LOCAL, SOCK_STREAM, 0, socks);
    // Non-atomic with respect to exec on platforms without SOCK_CLOEXEC.
    if (result == 0 && cloexec &&
        (fcntl(socks[0], F_SETFD, FD_CLOEXEC) == -1 || fcntl(socks[1], F_SETFD, FD_CLOEXEC) == -1)) {
        const int error = errno;
        closePair();
        errno = error;
        return -1;
    }
    return result;
    #endif
#endif
}
