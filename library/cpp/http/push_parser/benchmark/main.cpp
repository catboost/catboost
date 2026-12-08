#include <library/cpp/http/push_parser/http_parser.h>

#include <library/cpp/testing/benchmark/bench.h>

#include <util/generic/singleton.h>
#include <util/stream/format.h>
#include <util/stream/str.h>
#include <util/stream/zlib.h>

namespace {
    TString MakeBody(size_t size) {
        TString body;
        body.reserve(size);
        for (size_t i = 0; i < size; ++i) {
            body.push_back('a' + i % 26);
        }
        return body;
    }

    TString ContentLengthResponse(const TString& body, TStringBuf extraHeaders = {}) {
        TStringStream msg;
        msg << "HTTP/1.1 200 OK\r\n"
               "Connection: Keep-Alive\r\n"
               "Content-Type: application/octet-stream\r\n"
            << extraHeaders
            << "Content-Length: " << body.size() << "\r\n\r\n"
            << body;
        return msg.Str();
    }

    TString ChunkedResponse(size_t chunkSize, size_t chunkCount) {
        TStringStream msg;
        msg << "HTTP/1.1 200 OK\r\n"
               "Connection: Keep-Alive\r\n"
               "Content-Type: application/octet-stream\r\n"
               "Transfer-Encoding: chunked\r\n\r\n";
        const TString chunk = MakeBody(chunkSize);
        for (size_t i = 0; i < chunkCount; ++i) {
            msg << Hex(chunkSize, 0) << "\r\n" << chunk << "\r\n";
        }
        msg << "0\r\n\r\n";
        return msg.Str();
    }

    TString GzipResponse(size_t size) {
        TStringStream gz;
        {
            TZLibCompress c(&gz, ZLib::GZip);
            c.Write(MakeBody(size));
            c.Finish();
        }
        return ContentLengthResponse(gz.Str(), "Content-Encoding: gzip\r\n");
    }

    struct TMessages {
        TString Small = ContentLengthResponse(MakeBody(100));
        TString Medium = ContentLengthResponse(MakeBody(16 << 10));
        TString Large = ContentLengthResponse(MakeBody(1 << 20));
        TString ChunkedSmall = ChunkedResponse(64, 64);
        TString ChunkedLarge = ChunkedResponse(16 << 10, 64);
        TString ChunkedLarge60 = ChunkedResponse(16 << 10, 60);
        TString ChunkedLarge70 = ChunkedResponse(16 << 10, 70);
        TString ChunkedOdd = ChunkedResponse(15000, 64);
        TString ChunkedHalf = ChunkedResponse(8 << 10, 100);
        TString Gzip = GzipResponse(16 << 10);
        TString Get = "GET /search?text=some+query&lr=213 HTTP/1.1\r\n"
                      "Host: example.com\r\n"
                      "User-Agent: benchmark\r\n"
                      "Accept-Encoding: gzip, deflate, br\r\n\r\n";
    };

    const TMessages& Messages() {
        return *Singleton<TMessages>();
    }

    class TBenchmarkChunkConsumer final : public IHttpChunkConsumer {
    public:
        bool OnBegin(const THttpParser&) override {
            return true;
        }

        void OnChunk(TString&& chunk) override {
            Y_DO_NOT_OPTIMIZE_AWAY(chunk.size());
        }
    };

    // parse the message fed by pieces of the given size (whole message if 0), like a network reader does
    template <class TIface>
    void ParseLoop(TIface& iface, const TString& msg, size_t pieceSize, THttpParser::TMessageType type = THttpParser::Response, IHttpChunkConsumer* consumer = nullptr) {
        if (!pieceSize) {
            pieceSize = msg.size();
        }
        for (size_t i = 0; i < iface.Iterations(); ++i) {
            THttpParser p(type);
            p.Prepare();
            p.SetChunkConsumer(consumer);
            bool done = false;
            for (size_t pos = 0; pos < msg.size() && !done; pos += pieceSize) {
                done = p.Parse(msg.data() + pos, Min(pieceSize, msg.size() - pos));
            }
            Y_ENSURE(done);
            Y_DO_NOT_OPTIMIZE_AWAY(p.DecodedContent().size());
        }
    }
}

Y_CPU_BENCHMARK(ContentLength_100B, iface) {
    ParseLoop(iface, Messages().Small, 0);
}

Y_CPU_BENCHMARK(ContentLength_16KB, iface) {
    ParseLoop(iface, Messages().Medium, 0);
}

Y_CPU_BENCHMARK(ContentLength_1MB_by16KB, iface) {
    ParseLoop(iface, Messages().Large, 16 << 10);
}

Y_CPU_BENCHMARK(Chunked_64x64B, iface) {
    ParseLoop(iface, Messages().ChunkedSmall, 0);
}

Y_CPU_BENCHMARK(Chunked_64x64B_by1KB, iface) {
    ParseLoop(iface, Messages().ChunkedSmall, 1 << 10);
}

Y_CPU_BENCHMARK(Chunked_64x16KB_by16KB, iface) {
    ParseLoop(iface, Messages().ChunkedLarge, 16 << 10);
}

Y_CPU_BENCHMARK(Chunked_64x16KB_by16KB_WithConsumer, iface) {
    TBenchmarkChunkConsumer consumer;
    ParseLoop(iface, Messages().ChunkedLarge, 16 << 10, THttpParser::Response, &consumer);
}

Y_CPU_BENCHMARK(Chunked_60x16KB_by16KB, iface) {
    ParseLoop(iface, Messages().ChunkedLarge60, 16 << 10);
}

Y_CPU_BENCHMARK(Chunked_70x16KB_by16KB, iface) {
    ParseLoop(iface, Messages().ChunkedLarge70, 16 << 10);
}

Y_CPU_BENCHMARK(Chunked_64x15000B_by16KB, iface) {
    ParseLoop(iface, Messages().ChunkedOdd, 16 << 10);
}

Y_CPU_BENCHMARK(Chunked_100x8KB_by16KB, iface) {
    ParseLoop(iface, Messages().ChunkedHalf, 16 << 10);
}

Y_CPU_BENCHMARK(Gzip_16KB, iface) {
    ParseLoop(iface, Messages().Gzip, 0);
}

Y_CPU_BENCHMARK(Get_NoBody, iface) {
    ParseLoop(iface, Messages().Get, 0, THttpParser::Request);
}
