#include "pipe.h"

#include <library/cpp/testing/unittest/registar.h>

Y_UNIT_TEST_SUITE(TPipeTest) {
    Y_UNIT_TEST(TestPipe) {
        const EOpenMode modes[] = {EOpenMode{}, EOpenMode{CloseOnExec}};
        for (EOpenMode mode : modes) {
            TPipe reader;
            TPipe writer;
            TPipe::Pipe(reader, writer, mode);
            for (const auto handle : {reader.GetHandle(), writer.GetHandle()}) {
#if defined(_win_)
                DWORD flags = 0;
                UNIT_ASSERT(GetHandleInformation(reinterpret_cast<HANDLE>(handle), &flags));
                UNIT_ASSERT_VALUES_EQUAL(bool(flags & HANDLE_FLAG_INHERIT), !(mode & CloseOnExec));
#else
                const int flags = fcntl(handle, F_GETFD);
                UNIT_ASSERT_GE(flags, 0);
                UNIT_ASSERT_VALUES_EQUAL(bool(flags & FD_CLOEXEC), bool(mode & CloseOnExec));
#endif
            }
            UNIT_ASSERT_VALUES_EQUAL(writer.Write("a", 1), 1);
            char byte = 0;
            UNIT_ASSERT_VALUES_EQUAL(reader.Read(&byte, 1), 1);
            UNIT_ASSERT_VALUES_EQUAL(byte, 'a');
        }
    }
} // Y_UNIT_TEST_SUITE(TPipeTest)
