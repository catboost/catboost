#include "socket.h"

#include "pair.h"
#include "pollerimpl.h"
#include "sock.h"

#include <library/cpp/testing/unittest/registar.h>

#include <util/string/builder.h>
#include <util/generic/vector.h>

#include <ctime>

#ifdef _linux_
    #include <chrono>
    #include <future>
    #include <linux/version.h>
    #include <sys/utsname.h>
#endif

class TSockTest: public TTestBase {
    UNIT_TEST_SUITE(TSockTest);
    UNIT_TEST(TestSock);
    UNIT_TEST(TestTimeout);
    UNIT_TEST(TestConnectInterrupted);
    UNIT_TEST(TestConnectInterruptData);
    UNIT_TEST(TestConnectInterruptWinsWhenBothReady);
    UNIT_TEST(TestConnectPollErrors);
    UNIT_TEST(TestConnectWithoutInterrupt);
    UNIT_TEST(TestConnectWithIdleInterruptSocket);
#if defined(_linux_)
    UNIT_TEST(TestConnectInterruptedWhileWaiting);
    UNIT_TEST(TestConnectTimeoutWithIdleInterruptSocket);
#endif
    UNIT_TEST(TestSocketPairInheritance);
#ifdef _win_
    UNIT_TEST(TestSocketPairOverlappedWithCloseOnExec);
#endif
#ifndef _win_ // Test hangs on Windows
    UNIT_TEST_EXCEPTION(TestConnectionRefused, yexception);
    UNIT_TEST(TestConnectRefusedWithIdleInterruptSocket);
    UNIT_TEST(TestConnectInvalidInterruptSocket);
#endif
    UNIT_TEST(TestNetworkResolutionError);
    UNIT_TEST(TestNetworkResolutionErrorMessage);
    UNIT_TEST(TestBrokenPipe);
    UNIT_TEST(TestClose);
    UNIT_TEST_SUITE_END();

public:
    void TestSock();
    void TestTimeout();
    void TestConnectionRefused();
#ifndef _win_
    void TestConnectRefusedWithIdleInterruptSocket();
    void TestConnectInvalidInterruptSocket();
#endif
    void TestConnectInterrupted();
    void TestConnectInterruptData();
    void TestConnectInterruptWinsWhenBothReady();
    void TestConnectPollErrors();
    void TestConnectWithoutInterrupt();
    void TestConnectWithIdleInterruptSocket();
#if defined(_linux_)
    void TestConnectInterruptedWhileWaiting();
    void TestConnectTimeoutWithIdleInterruptSocket();
#endif
    void TestSocketPairInheritance();
#ifdef _win_
    void TestSocketPairOverlappedWithCloseOnExec();
#endif
    void TestNetworkResolutionError();
    void TestNetworkResolutionErrorMessage();
    void TestBrokenPipe();
    void TestClose();
};

UNIT_TEST_SUITE_REGISTRATION(TSockTest);

void TSockTest::TestSock() {
    TNetworkAddress addr("yandex.ru", 80);
    TSocket s(addr);
    TSocketOutput so(s);
    TSocketInput si(s);
    const TStringBuf req = "GET / HTTP/1.1\r\nHost: yandex.ru\r\n\r\n";

    so.Write(req.data(), req.size());

    UNIT_ASSERT(!si.ReadLine().empty());
}

void TSockTest::TestTimeout() {
    static const int timeout = 1000;
    i64 startTime = millisec();
    try {
        TNetworkAddress addr("localhost", 1313);
        TSocket s(addr, TDuration::MilliSeconds(timeout));
    } catch (const yexception&) {
    }
    int realTimeout = (int)(millisec() - startTime);
    if (realTimeout > timeout + 2000) {
        TString err = TStringBuilder() << "Timeout exceeded: " << realTimeout << " ms (expected " << timeout << " ms)";
        UNIT_FAIL(err);
    }
}

namespace {
    struct TInterruptPair {
        TSocketHolder Reader;
        TSocketHolder Writer;

        TInterruptPair() {
            SOCKET pair[2];
            UNIT_ASSERT_VALUES_EQUAL(SocketPair(pair, false, true), 0);
            Reader = TSocketHolder(pair[0]);
            Writer = TSocketHolder(pair[1]);
        }
    };

    void WaitReadable(SOCKET socket) {
        pollfd fd = {socket, POLLIN, 0};
        UNIT_ASSERT_VALUES_EQUAL(PollD(&fd, 1, TDuration::Seconds(2).ToDeadLine()), 1);
        UNIT_ASSERT(fd.revents & (POLLIN | POLLHUP));
    }

    bool IsConnectInterrupted(const TSystemError& e) {
        return e.Status() == ECANCELED;
    }
} // namespace

static TNetworkAddress ListenOnLoopback(TInetStreamSocket& listener, int backlog) {
    TSockAddrInet address("127.0.0.1", 0);
    TBaseSocket::Check(listener.Bind(&address), "bind");
    TBaseSocket::Check(listener.Listen(backlog), "listen");
    return TNetworkAddress("127.0.0.1", address.GetPort());
}

void TSockTest::TestConnectInterrupted() {
    TInetStreamSocket listener;
    const auto target = ListenOnLoopback(listener, 1);
    const TInterruptPair interrupt;
    interrupt.Writer.ShutDown(SHUT_WR);
    WaitReadable(interrupt.Reader);

    UNIT_ASSERT_EXCEPTION_SATISFIES(
        TSocket(target, TDuration::Seconds(2).ToDeadLine(), interrupt.Reader),
        TSystemError, IsConnectInterrupted);
    pollfd pending = {listener, POLLIN, 0};
    UNIT_ASSERT_VALUES_EQUAL(PollD(&pending, 1, TInstant::Zero()), -ETIMEDOUT);
}

void TSockTest::TestConnectInterruptData() {
    TInetStreamSocket listener;
    const auto target = ListenOnLoopback(listener, 1);
    const TInterruptPair interrupt;
    UNIT_ASSERT_VALUES_EQUAL(send(interrupt.Writer, "!", 1, 0), 1);
    WaitReadable(interrupt.Reader);

    UNIT_ASSERT_EXCEPTION_SATISFIES(
        TSocket(target, TDuration::Seconds(2).ToDeadLine(), interrupt.Reader),
        TSystemError, IsConnectInterrupted);

    // The caller can consume the signal and reuse the same interrupt socket.
    WaitReadable(interrupt.Reader);
    char byte = 0;
    UNIT_ASSERT_VALUES_EQUAL(recv(interrupt.Reader, &byte, 1, 0), 1);
    UNIT_ASSERT_VALUES_EQUAL(byte, '!');
    TSocket client(target, TDuration::Seconds(2).ToDeadLine(), interrupt.Reader);
    WaitReadable(listener);
}

void TSockTest::TestConnectInterruptWinsWhenBothReady() {
    const TInterruptPair connection;
    const TInterruptPair interrupt;
    interrupt.Writer.ShutDown(SHUT_WR);
    WaitReadable(interrupt.Reader);

    // Both events are already observable, independent of connect timing and listen backlog.
    pollfd ready[] = {{connection.Reader, POLLOUT, 0}, {interrupt.Reader, POLLIN, 0}};
    UNIT_ASSERT_VALUES_EQUAL(PollD(ready, 2, TInstant::Zero()), 2);
    UNIT_ASSERT_EXCEPTION_SATISFIES(
        WaitForConnect(connection.Reader, interrupt.Reader, TInstant::Zero()),
        TSystemError, IsConnectInterrupted);
}

void TSockTest::TestConnectPollErrors() {
    pollfd interrupt = {};
    UNIT_ASSERT_EXCEPTION_SATISFIES(
        CheckConnectPoll(-EINVAL, interrupt),
        TSystemError, [](const TSystemError& e) { return e.Status() == EINVAL; });
    interrupt.revents = POLLNVAL;
#if defined(_win_)
    constexpr int expected = ENOTSOCK;
#else
    constexpr int expected = EBADF;
#endif
    UNIT_ASSERT_EXCEPTION_SATISFIES(
        CheckConnectPoll(1, interrupt),
        TSystemError, [](const TSystemError& e) { return e.Status() == expected; });
}

void TSockTest::TestConnectWithoutInterrupt() {
    TInetStreamSocket listener;
    const auto target = ListenOnLoopback(listener, 1);
    TSocket regular(target, TDuration::Seconds(2).ToDeadLine());
    TStreamSocket first;
    WaitReadable(listener);
    TBaseSocket::Check(listener.Accept(&first), "accept");
    TSocket disabled(target, TDuration::Seconds(2).ToDeadLine(), INVALID_SOCKET);
    WaitReadable(listener);
}

#ifndef _win_
void TSockTest::TestConnectRefusedWithIdleInterruptSocket() {
    // Reserve a local port without listening, so no other process can accept the connection.
    TInetStreamSocket reserved;
    TSockAddrInet address("127.0.0.1", 0);
    TBaseSocket::Check(reserved.Bind(&address), "bind");
    const TNetworkAddress target("127.0.0.1", address.GetPort());
    const TInterruptPair interrupt;
    UNIT_ASSERT_EXCEPTION_SATISFIES(
        TSocket(target, TDuration::Seconds(2).ToDeadLine(), interrupt.Reader),
        TSystemError, [](const TSystemError& e) { return e.Status() == ECONNREFUSED; });
}

void TSockTest::TestConnectInvalidInterruptSocket() {
    TInetStreamSocket listener;
    const auto target = ListenOnLoopback(listener, 1);
    // Avoid a race with other threads reusing a recently closed descriptor.
    UNIT_ASSERT_EXCEPTION_SATISFIES(
        TSocket(target, TDuration::Seconds(2).ToDeadLine(), Max<SOCKET>()),
        TSystemError, [](const TSystemError& e) { return e.Status() == EBADF; });
}
#endif

void TSockTest::TestConnectWithIdleInterruptSocket() {
    TInetStreamSocket listener;
    const auto target = ListenOnLoopback(listener, 1);

    const TInterruptPair interrupt;

    TSocket client(target, TDuration::Seconds(2).ToDeadLine(), interrupt.Reader);
    WaitReadable(listener);
    TStreamSocket server;
    TBaseSocket::Check(listener.Accept(&server), "accept");

    SetSocketTimeout(server, 2);
    UNIT_ASSERT_VALUES_EQUAL(client.Send("x", 1), 1);
    char byte = 0;
    UNIT_ASSERT_VALUES_EQUAL(server.Recv(&byte, 1), 1);
    UNIT_ASSERT_VALUES_EQUAL(byte, 'x');
}

#if defined(_linux_)
static TSocket FillConnectionBacklog(const TNetworkAddress& target, TInetStreamSocket& listener) {
    // Linux allows one queued connection with backlog zero. Keep it queued.
    TSocket queued(target, TDuration::Seconds(2));
    WaitReadable(listener);
    return queued;
}

void TSockTest::TestConnectInterruptedWhileWaiting() {
    TInetStreamSocket listener;
    const auto target = ListenOnLoopback(listener, 0);
    const auto queued = FillConnectionBacklog(target, listener);

    const TInterruptPair interrupt;

    std::promise<void> started;
    auto starting = started.get_future();
    auto connecting = std::async(std::launch::async, [&] {
        started.set_value();
        return TSocket(target, TDuration::Seconds(5).ToDeadLine(), interrupt.Reader);
    });
    UNIT_ASSERT(starting.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    const auto pending = connecting.wait_for(std::chrono::milliseconds(150));
    interrupt.Writer.ShutDown(SHUT_WR);

    UNIT_ASSERT(pending == std::future_status::timeout);
    UNIT_ASSERT(connecting.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    UNIT_ASSERT_EXCEPTION_SATISFIES(
        connecting.get(), TSystemError, IsConnectInterrupted);
}

void TSockTest::TestConnectTimeoutWithIdleInterruptSocket() {
    TInetStreamSocket listener;
    const auto target = ListenOnLoopback(listener, 0);
    const auto queued = FillConnectionBacklog(target, listener);

    const TInterruptPair interrupt;

    UNIT_ASSERT_EXCEPTION_SATISFIES(
        TSocket(target, TDuration::MilliSeconds(200).ToDeadLine(), interrupt.Reader),
        TSystemError, [](const TSystemError& e) { return e.Status() == ETIMEDOUT; });
}
#endif

void TSockTest::TestSocketPairInheritance() {
    for (bool cloexec : {false, true}) {
        SOCKET pair[2];
        UNIT_ASSERT_VALUES_EQUAL(SocketPair(pair, false, cloexec), 0);
        const TSocketHolder first(pair[0]);
        const TSocketHolder second(pair[1]);

        for (int index = 0; index < 2; ++index) {
            const SOCKET fd = pair[index];
#if defined(_win_)
            DWORD flags = 0;
            UNIT_ASSERT(GetHandleInformation(reinterpret_cast<HANDLE>(fd), &flags));
            UNIT_ASSERT_VALUES_EQUAL_C(bool(flags & HANDLE_FLAG_INHERIT), !cloexec, "endpoint " << index);
#else
            const int flags = fcntl(fd, F_GETFD);
            UNIT_ASSERT_GE(flags, 0);
            UNIT_ASSERT_VALUES_EQUAL_C(bool(flags & FD_CLOEXEC), cloexec, "endpoint " << index);
#endif
        }
    }
}

#ifdef _win_
void TSockTest::TestSocketPairOverlappedWithCloseOnExec() {
    for (bool overlapped : {false, true}) {
        SOCKET pair[2];
        UNIT_ASSERT_VALUES_EQUAL(SocketPair(pair, overlapped, true), 0);
        const TSocketHolder first(pair[0]);
        const TSocketHolder second(pair[1]);

        for (int index = 0; index < 2; ++index) {
            // A completion port can only be associated with a handle opened for overlapped I/O.
            const HANDLE port = CreateIoCompletionPort(reinterpret_cast<HANDLE>(pair[index]), nullptr, 0, 0);
            const auto error = port ? ERROR_SUCCESS : GetLastError();
            if (port) {
                CloseHandle(port);
            }
            UNIT_ASSERT_VALUES_EQUAL_C(port != nullptr, overlapped, "endpoint " << index << ", Windows error " << error);
        }
    }
}
#endif

void TSockTest::TestConnectionRefused() {
    TNetworkAddress addr("localhost", 1313);
    TSocket s(addr);
}

void TSockTest::TestNetworkResolutionError() {
    TString errMsg;
    try {
        TNetworkAddress addr("", 0);
    } catch (const TNetworkResolutionError& e) {
        errMsg = e.what();
    }

    if (errMsg.empty()) {
        return; // on Windows getaddrinfo("", 0, ...) returns "OK"
    }

    int expectedErr = EAI_NONAME;
    TString expectedErrMsg = gai_strerror(expectedErr);
    if (errMsg.find(expectedErrMsg) == TString::npos) {
        UNIT_FAIL("TNetworkResolutionError contains\nInvalid msg: " + errMsg + "\nExpected msg: " + expectedErrMsg + "\n");
    }
}

void TSockTest::TestNetworkResolutionErrorMessage() {
#ifdef _unix_
    auto str = [](int code) -> TString {
        return TNetworkResolutionError(code).what();
    };

    auto expected = [](int code) -> TString {
        return gai_strerror(code);
    };

    struct TErrnoGuard {
        TErrnoGuard()
            : PrevValue_(errno)
        {
        }

        ~TErrnoGuard() {
            errno = PrevValue_;
        }

    private:
        int PrevValue_;
    } g;

    UNIT_ASSERT_VALUES_EQUAL(expected(0) + "(0): ", str(0));
    UNIT_ASSERT_VALUES_EQUAL(expected(-9) + "(-9): ", str(-9));

    errno = 0;
    UNIT_ASSERT_VALUES_EQUAL(expected(EAI_SYSTEM) + "(" + IntToString<10>(EAI_SYSTEM) + "; errno=0): ",
                             str(EAI_SYSTEM));
    errno = 110;
    UNIT_ASSERT_VALUES_EQUAL(expected(EAI_SYSTEM) + "(" + IntToString<10>(EAI_SYSTEM) + "; errno=110): ",
                             str(EAI_SYSTEM));
#endif
}

class TTempEnableSigPipe {
public:
    TTempEnableSigPipe() {
        OriginalSigHandler_ = signal(SIGPIPE, SIG_DFL);
        Y_ABORT_UNLESS(OriginalSigHandler_ != SIG_ERR);
    }

    ~TTempEnableSigPipe() {
        auto ret = signal(SIGPIPE, OriginalSigHandler_);
        Y_ABORT_UNLESS(ret != SIG_ERR);
    }

private:
    void (*OriginalSigHandler_)(int);
};

void TSockTest::TestBrokenPipe() {
    TTempEnableSigPipe guard;

    SOCKET socks[2];

    int ret = SocketPair(socks);
    UNIT_ASSERT_VALUES_EQUAL(ret, 0);

    TSocket sender(socks[0]);
    TSocket receiver(socks[1]);
    receiver.ShutDown(SHUT_RDWR);
    int sent = sender.Send("FOO", 3);
    UNIT_ASSERT(sent < 0);

    IOutputStream::TPart parts[] = {
        {"foo", 3},
        {"bar", 3},
    };
    sent = sender.SendV(parts, 2);
    UNIT_ASSERT(sent < 0);
}

void TSockTest::TestClose() {
    SOCKET socks[2];

    UNIT_ASSERT_EQUAL(SocketPair(socks), 0);
    TSocket receiver(socks[1]);

    UNIT_ASSERT_EQUAL(static_cast<SOCKET>(receiver), socks[1]);

#if defined _linux_
    UNIT_ASSERT_GE(fcntl(socks[1], F_GETFD), 0);
    receiver.Close();
    UNIT_ASSERT_EQUAL(fcntl(socks[1], F_GETFD), -1);
#else
    receiver.Close();
#endif

    UNIT_ASSERT_EQUAL(static_cast<SOCKET>(receiver), INVALID_SOCKET);
}

class TPollTest: public TTestBase {
    UNIT_TEST_SUITE(TPollTest);
    UNIT_TEST(TestPollInOut);
    UNIT_TEST_SUITE_END();

public:
    inline TPollTest() {
        srand(static_cast<unsigned int>(time(nullptr)));
    }

    void TestPollInOut();

private:
    sockaddr_in GetAddress(ui32 ip, ui16 port);
    SOCKET CreateSocket();
    SOCKET StartServerSocket(ui16 port, int backlog);
    SOCKET StartClientSocket(ui32 ip, ui16 port);
    SOCKET AcceptConnection(SOCKET serverSocket);
};

UNIT_TEST_SUITE_REGISTRATION(TPollTest);

sockaddr_in TPollTest::GetAddress(ui32 ip, ui16 port) {
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(ip);
    return addr;
}

SOCKET TPollTest::CreateSocket() {
    SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) {
        ythrow yexception() << "Can not create socket (" << LastSystemErrorText() << ")";
    }
    return s;
}

SOCKET TPollTest::StartServerSocket(ui16 port, int backlog) {
    TSocketHolder s(CreateSocket());
    sockaddr_in addr = GetAddress(ntohl(INADDR_ANY), port);
    if (bind(s, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        ythrow yexception() << "Can not bind server socket (" << LastSystemErrorText() << ")";
    }
    if (listen(s, backlog) == SOCKET_ERROR) {
        ythrow yexception() << "Can not listen on server socket (" << LastSystemErrorText() << ")";
    }
    return s.Release();
}

SOCKET TPollTest::StartClientSocket(ui32 ip, ui16 port) {
    TSocketHolder s(CreateSocket());
    sockaddr_in addr = GetAddress(ip, port);
    if (connect(s, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
        ythrow yexception() << "Can not connect client socket (" << LastSystemErrorText() << ")";
    }
    return s.Release();
}

SOCKET TPollTest::AcceptConnection(SOCKET serverSocket) {
    SOCKET connectedSocket = accept(serverSocket, nullptr, nullptr);
    if (connectedSocket == INVALID_SOCKET) {
        ythrow yexception() << "Can not accept connection on server socket (" << LastSystemErrorText() << ")";
    }
    return connectedSocket;
}

void TPollTest::TestPollInOut() {
#ifdef _win_
    const size_t socketCount = 1000;

    ui16 port = static_cast<ui16>(1300 + rand() % 97);
    TSocketHolder serverSocket = StartServerSocket(port, socketCount);

    ui32 localIp = ntohl(inet_addr("127.0.0.1"));

    TVector<TSimpleSharedPtr<TSocketHolder>> clientSockets;
    TVector<TSimpleSharedPtr<TSocketHolder>> connectedSockets;
    TVector<pollfd> fds;

    for (size_t i = 0; i < socketCount; ++i) {
        TSimpleSharedPtr<TSocketHolder> clientSocket(new TSocketHolder(StartClientSocket(localIp, port)));
        clientSockets.push_back(clientSocket);

        if (i % 5 == 0 || i % 5 == 2) {
            char buffer = 'c';
            if (send(*clientSocket, &buffer, 1, 0) == -1) {
                ythrow yexception() << "Can not send (" << LastSystemErrorText() << ")";
            }
        }

        TSimpleSharedPtr<TSocketHolder> connectedSocket(new TSocketHolder(AcceptConnection(serverSocket)));
        connectedSockets.push_back(connectedSocket);

        if (i % 5 == 2 || i % 5 == 3) {
            closesocket(*clientSocket);
            shutdown(*clientSocket, SD_BOTH);
        }
    }

    int expectedCount = 0;
    for (size_t i = 0; i < connectedSockets.size(); ++i) {
        pollfd fd = {(i % 5 == 4) ? INVALID_SOCKET : static_cast<SOCKET>(*connectedSockets[i]), POLLIN | POLLOUT, 0};
        fds.push_back(fd);
        if (i % 5 != 4) {
            ++expectedCount;
        }
    }

    int polledCount = poll(&fds[0], fds.size(), INFTIM);
    UNIT_ASSERT_EQUAL(expectedCount, polledCount);

    for (size_t i = 0; i < connectedSockets.size(); ++i) {
        short revents = fds[i].revents;
        if (i % 5 == 0) {
            UNIT_ASSERT_EQUAL(static_cast<short>(POLLRDNORM | POLLWRNORM), revents);
        } else if (i % 5 == 1) {
            UNIT_ASSERT_EQUAL(static_cast<short>(POLLOUT | POLLWRNORM), revents);
        } else if (i % 5 == 2) {
            UNIT_ASSERT_EQUAL(static_cast<short>(POLLHUP | POLLRDNORM | POLLWRNORM), revents);
        } else if (i % 5 == 3) {
            UNIT_ASSERT_EQUAL(static_cast<short>(POLLHUP | POLLWRNORM), revents);
        } else if (i % 5 == 4) {
            UNIT_ASSERT_EQUAL(static_cast<short>(POLLNVAL), revents);
        }
    }
#endif
}
