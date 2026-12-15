#include "str.h"

#include <util/generic/bitops.h>

static constexpr size_t MIN_BUFFER_GROW_SIZE = 16;

TStringInput::~TStringInput() = default;

size_t TStringInput::DoNext(const void** ptr, size_t len) {
    len = Min(len, S_->size() - Pos_);
    *ptr = S_->data() + Pos_;
    Pos_ += len;
    return len;
}

void TStringInput::DoUndo(size_t len) {
    Y_ABORT_UNLESS(len <= Pos_);
    Pos_ -= len;
}

TStringOutput::~TStringOutput() = default;

size_t TStringOutput::DoNext(void** ptr) {
    if (S_->size() == S_->capacity()) {
        S_->reserve(FastClp2(S_->capacity() + MIN_BUFFER_GROW_SIZE));
    }
    size_t previousSize = S_->size();
    ResizeUninitialized(*S_, S_->capacity());
    *ptr = S_->begin() + previousSize;
    return S_->size() - previousSize;
}

void TStringOutput::DoUndo(size_t len) {
    Y_ABORT_UNLESS(len <= S_->size(), "trying to undo more bytes than actually written");
    S_->resize(S_->size() - len);
}

void TStringOutput::DoWrite(const void* buf, size_t len) {
    S_->append((const char*)buf, len);
}

void TStringOutput::DoWriteC(char c) {
    S_->push_back(c);
}

TStringStream::~TStringStream() = default;

size_t TStdStringOutputStream::DoNext(void** ptr) {
    const size_t size = Data_.size();
    if (size == Data_.capacity()) {
        Data_.reserve(FastClp2(size + MIN_BUFFER_GROW_SIZE));
    }
    ResizeUninitialized(Data_, Data_.capacity());
    *ptr = Data_.data() + size;
    return Data_.size() - size;
}

void TStdStringOutputStream::DoUndo(size_t len) {
    Y_ABORT_UNLESS(len <= Data_.size(), "trying to undo more bytes than actually written");
    Data_.resize(Data_.size() - len);
}

void TStdStringOutputStream::DoWrite(const void* buf, size_t len) {
    Data_.append(static_cast<const char*>(buf), len);
}

void TStdStringOutputStream::DoWriteC(char c) {
    Data_.push_back(c);
}

size_t TStdStringStream::DoRead(void* buf, size_t len) {
    Pos_ = Min(Pos_, Size());
    const auto count = Str().copy(static_cast<char*>(buf), len, Pos_);
    Pos_ += count;
    return count;
}

size_t TStdStringStream::DoReadTo(TString& line, char delimiter) {
    if (Pos_ >= Size()) {
        return 0;
    }
    const size_t start = Pos_;
    const size_t end = Str().find(delimiter, start);
    line.assign(Data() + start, (end == std::string::npos ? Size() : end) - start);
    Pos_ = end == std::string::npos ? Size() : end + 1;
    return Pos_ - start;
}
