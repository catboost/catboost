# In-memory streams: choosing an interface and a buffer

* **Reading one byte at a time:** if the source supports `IZeroCopyInput`, pass it as `IZeroCopyInput&` and call `ReadChar(c)`. Passing it as `IInputStream&` bypasses the fast path.
* **Reading blocks and lines:** `IInputStream&` is sufficient for `Read` and `ReadLine`. For frequent small reads, use `IZeroCopyInput::Next` if the caller can process the returned memory directly.
* **Building a string:** prefer `TStdStringOutputStream` for new code. Use `TStdStringStream` if you also need to read from the same stream. Call `Reserve` up front if you know the output size.
* **Writing one byte at a time:** use `Write(c)`. Calling `Next` and `Undo` for every byte costs more. Use `Next` when you can fill a whole region of the buffer at once.

## Reading

`ReadChar` is non-virtual. The **static type at the call site** determines which implementation runs, including inside helper functions:

```cpp
TMemoryInput source(text.data(), text.size());
IInputStream& generic = source;
IZeroCopyInput& zeroCopy = source;
char c;
generic.ReadChar(c);  // DoRead(&c, 1) → DoNext → memcpy
zeroCopy.ReadChar(c); // DoNext(&ptr, 1) → *ptr
source.ReadChar(c);   // Same path as zeroCopy
```

`IZeroCopyInput::ReadChar` hides the base class method. It avoids one virtual call and a `memcpy` whose length is only known at runtime. `TFrozenMemoryInput` preserves the original read path for comparison.

| ReadChar, 20 MB | IInputStream&, ms | IZeroCopyInput&, ms | Concrete, ms |
|---|---:|---:|---:|
| TFrozenMemoryInput | 135.13 ± 3.55 | — | 135.34 ± 3.67 |
| TMemoryInput | 136.22 ± 12.49 | 48.00 ± 0.16 | 45.99 ± 0.08 |
| TStringInput | 146.26 ± 22.16 | 48.50 ± 0.22 | 48.09 ± 0.48 |
| TBufferInput | 144.44 ± 18.84 | 49.91 ± 0.17 | 40.95 ± 0.14 |
| TStringStream | 140.68 ± 15.29 | 50.11 ± 1.85 | 47.30 ± 0.62 |
| TStdStringStream | 125.84 ± 10.54 | — | 33.91 ± 0.76 |

For `TMemoryInput`, calling `ReadChar` through `IZeroCopyInput&` was 2.8× faster than through `IInputStream&`. Even with the concrete type visible, `DoNext` remained a virtual call. `TStdStringStream::ReadChar` reads directly from a `std::string`. The compiler fully inlined it when the concrete type was visible, making it 3.7× faster than the `IInputStream&` path.

### Blocks and lines: 100 bytes and 4 KiB

Neither `Read` (including `Read(&c, 1)`) nor `ReadLine` has a separate fast path for `IZeroCopyInput&`. Changing the static type did not yield the consistent speedup seen with `ReadChar`. For `std::istringstream`, the base interface is `std::istream&` and the line reader is `std::getline`.

| Stream | Static type | Read(100), ms | Read(4096), ms | ReadLine 100 B, ms | ReadLine 4 KiB, ms |
|---|---|---:|---:|---:|---:|
| TMemoryInput | IInputStream& | 1.91 ± 0.13 | 0.79 ± 0.07 | 4.76 ± 0.18 | 0.96 ± 0.05 |
| | IZeroCopyInput& | 2.13 ± 0.32 | 0.84 ± 0.07 | 4.91 ± 0.29 | 0.95 ± 0.06 |
| | Concrete | 1.89 ± 0.09 | 0.69 ± 0.04 | 4.97 ± 0.07 | 0.94 ± 0.06 |
| TStringInput | IInputStream& | 1.97 ± 0.13 | 0.78 ± 0.02 | 5.03 ± 0.53 | 1.01 ± 0.08 |
| | IZeroCopyInput& | 1.98 ± 0.18 | 0.80 ± 0.08 | 4.90 ± 0.14 | 0.99 ± 0.05 |
| | Concrete | 1.91 ± 0.21 | 0.68 ± 0.04 | 5.18 ± 0.35 | 1.07 ± 0.16 |
| TBufferInput | IInputStream& | 2.02 ± 0.10 | 0.72 ± 0.02 | 4.97 ± 0.54 | 0.98 ± 0.02 |
| | IZeroCopyInput& | 1.96 ± 0.16 | 0.74 ± 0.05 | 4.71 ± 0.19 | 0.94 ± 0.04 |
| | Concrete | 1.73 ± 0.20 | 0.65 ± 0.03 | 4.88 ± 0.38 | 1.01 ± 0.11 |
| TBufferStream | IInputStream& | 2.13 ± 0.29 | 0.62 ± 0.12 | 5.29 ± 0.84 | 0.82 ± 0.04 |
| | IZeroCopyInput& | 1.91 ± 0.06 | 0.61 ± 0.09 | 5.48 ± 0.66 | 0.84 ± 0.07 |
| | Concrete | 1.81 ± 0.24 | 0.54 ± 0.04 | 4.76 ± 0.18 | 0.90 ± 0.08 |
| TStringStream | IInputStream& | 2.13 ± 0.20 | 0.71 ± 0.07 | 5.09 ± 0.39 | 0.96 ± 0.03 |
| | IZeroCopyInput& | 1.96 ± 0.09 | 0.69 ± 0.04 | 5.73 ± 1.13 | 1.00 ± 0.08 |
| | Concrete | 2.28 ± 0.47 | 0.68 ± 0.03 | 5.30 ± 0.44 | 1.02 ± 0.05 |
| TCachedRefStream | IInputStream& | 2.03 ± 0.17 | 0.74 ± 0.06 | 5.08 ± 0.34 | 1.00 ± 0.06 |
| | IZeroCopyInput& | 2.09 ± 0.22 | 0.68 ± 0.04 | 5.08 ± 0.24 | 1.07 ± 0.08 |
| | Concrete | 2.10 ± 0.06 | 0.79 ± 0.16 | 5.23 ± 0.22 | 0.99 ± 0.06 |
| TStdStringStream | IInputStream& | 1.86 ± 0.13 | 0.69 ± 0.03 | 4.61 ± 0.17 | 0.96 ± 0.04 |
| | Concrete | 1.96 ± 0.37 | 0.74 ± 0.09 | 4.43 ± 0.17 | 0.96 ± 0.03 |
| std::istringstream | std::istream& | 3.72 ± 0.20 | 0.78 ± 0.06 | 6.32 ± 0.19 | 1.02 ± 0.05 |
| | Concrete | 3.49 ± 0.18 | 0.73 ± 0.02 | 6.37 ± 0.13 | 1.01 ± 0.06 |

The 20 MB input contains either 200,000 lines of 100 bytes or 4,883 lines of up to 4 KiB. With the longer lines, `TMemoryInput` via `IInputStream&` took about one fifth as long to read the entire input using `ReadLine`. The difference between `TStringStream` and `TStdStringStream` on long lines was within the observed variation.

### Alternating reads: 1 → 5 → 10 → 32 bytes

This separate run used nine repetitions. The first three timing columns compare `Read(buf, len)` across static types. The last two measure `Next(&ptr, len)` without copying or processing the returned bytes.

| Stream | Read: base interface, ms | Read: IZeroCopyInput&, ms | Read: Concrete, ms | Next: IZeroCopyInput&, ms | Next: Concrete, ms |
|---|---:|---:|---:|---:|---:|
| TMemoryInput | 11.25 ± 0.79 | 10.97 ± 0.40 | 12.06 ± 0.91 | 3.87 ± 0.03 | 3.86 ± 0.04 |
| TStringInput | 10.95 ± 0.18 | 10.95 ± 0.28 | 12.24 ± 0.98 | 4.43 ± 0.06 | 3.92 ± 0.16 |
| TBufferInput | 10.22 ± 0.10 | 10.35 ± 0.16 | 10.49 ± 0.15 | 3.30 ± 0.02 | 2.79 ± 0.02 |
| TBufferStream | 10.35 ± 0.15 | 10.54 ± 0.63 | 10.70 ± 0.70 | 3.36 ± 0.12 | 2.78 ± 0.02 |
| TStringStream | 10.95 ± 0.11 | 11.27 ± 0.72 | 11.69 ± 0.53 | 4.53 ± 0.26 | 3.88 ± 0.08 |
| TCachedRefStream | 11.10 ± 0.58 | 10.97 ± 0.08 | 11.41 ± 0.73 | 4.41 ± 0.04 | 3.87 ± 0.03 |
| TStdStringStream | 9.89 ± 0.14 | — | 9.94 ± 0.21 | — | — |
| std::istringstream | 21.35 ± 0.15 | — | 21.34 ± 0.17 | — | — |

Knowing the concrete type did not consistently speed up `Read`. Through the same `IZeroCopyInput&`, `Next` was 2.5–3.1× faster than `Read`. This comparison applies when the caller can finish processing the returned range before the next stream operation.

## Writing

When building a string locally, you can transfer the buffer to either `TString` or `std::string`:

```cpp
TStdStringOutputStream out;
out << "count=" << count;
return std::move(out).ToTString(); // Or std::move(out).Str() for std::string
```

Use `TStringStream` if you need a mutable `TString&` while building the result. `TBufferStream` works well for binary data. Converting its `TBuffer` to `TString` requires a copy, which the benchmark excludes.

| Writes via IOutputStream&, 20 MB | Single byte, ms | 100-byte blocks, ms | Alternating, ms | Alternating with Reserve, ms |
|---|---:|---:|---:|---:|
| TStringStream | 99.22 ± 4.47 | 12.96 ± 0.54 | 25.01 ± 0.72 | 12.94 ± 0.03 |
| TCachedRefStream | 79.33 ± 4.04 | 13.17 ± 0.90 | 24.61 ± 0.61 | 11.86 ± 0.05 |
| TStdStringOutputStream | 80.40 ± 3.50 | 12.63 ± 0.53 | 22.87 ± 0.55 | 11.29 ± 0.05 |
| TStdStringStream | 81.88 ± 1.33 | 13.21 ± 0.62 | 23.52 ± 0.92 | 11.37 ± 0.11 |
| TBufferStream | 72.69 ± 1.02 | 15.34 ± 1.07 | 24.05 ± 0.64 | 9.74 ± 0.03 |

`TStringOutput` calls `TString::push_back` or `TString::append`. In this build, `MutRef()` checks `IsDetached()` even with `USE_COW=no`. It checks for unique ownership on each write but only copies shared storage. The benchmark-only `TCachedRefStream` caches a reference to the underlying string, while `TStdStringOutputStream` owns a `std::string` directly. Both reduced single-byte write time by about 20% compared with `TStringStream`. For 100-byte blocks without `Reserve`, the differences between string streams were within the observed variation.

### Does IZeroCopyOutput need a separate Write(char)?

| Single-byte writes, 20 MB | IOutputStream&, ms | IZeroCopyOutput&, ms | Concrete, ms | Next + Undo per byte, ms |
|---|---:|---:|---:|---:|
| TStringStream | 99.22 ± 4.47 | 95.91 ± 3.24 | 100.44 ± 2.66 | 270.45 ± 2.92 |
| TStdStringOutputStream | 80.40 ± 3.50 | 82.11 ± 3.42 | 79.91 ± 4.13 | 194.71 ± 5.36 |
| TBufferStream | 72.69 ± 1.02 | 73.59 ± 1.59 | 72.88 ± 0.61 | 117.88 ± 1.18 |

`IOutputStream::Write(char)` already dispatches to a specialized `DoWriteC` in one virtual call for the streams tested. `IZeroCopyOutput::Next` cannot request exactly one byte. To keep the stream size correct after each write, the caller must return any unused space with `Undo`. This was 1.6–2.8× slower than `Write(char)`. For string streams, `WriteNextChar` runs only when `resize_uninitialized` is available. Otherwise, each `Next` could zero-fill all spare capacity.

## Reproducing the results

Run from `util/stream/bench`:

```bash
ya make -r
taskset -c 25 ./stream_bench --benchmark_repetitions=5 --benchmark_enable_random_interleaving=true --benchmark_report_aggregates_only=true
taskset -c 25 ./stream_bench --benchmark_filter='^(Read|Next)Alternating<' --benchmark_repetitions=9 --benchmark_enable_random_interleaving=true --benchmark_report_aggregates_only=true
```

The tables report mean CPU time ± sample standard deviation over five repetitions (nine for alternating reads). The benchmarks ran on one pinned CPU core on Linux x86-64 in release mode with `USE_COW=no`. Lower is better.

Each pass processes 20,000,000 bytes. Input lines contain 100 or 4,096 bytes including the trailing `\n`. The last line may be shorter and also ends in `\n`. Read benchmarks reuse the input buffer and exclude data preparation and stream construction. Write benchmarks include buffer allocation, growth, and deallocation. `Alternating` cycles through 1-, 5-, 10-, and 32-byte requests using the block API and includes the final partial block.

* `Interface`: the loop runs in a separate translation unit (`workloads.cpp`) and receives a reference to the base interface. For `Next`, that interface is `IZeroCopyInput&`.
* `Concrete`: the same loop runs where the stream is constructed, so the compiler can see the concrete type. This alone does not guarantee devirtualization.
* `IZeroCopyInput`: the loop calls `ReadChar`, `Read`, or `ReadLine` through `IZeroCopyInput&` in a separate translation unit.
* `IZeroCopyOutput`: the loop writes one byte at a time through `IZeroCopyOutput&` in a separate translation unit.
