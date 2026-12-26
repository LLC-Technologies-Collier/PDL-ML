# Contributing to the `PDL::ML` Ecosystem

Thank you for contributing to `PDL::ML`, `PDL::IO::*`, and `Alien::*` under `PDLPorters`.

## Architecture & Best Practices

### 1. Pure-C ABI Firewalls for Native C++ Engines
- Keep C++17/20 runtimes behind a thin C99 XS wrapper (`*.xs`) calling a separate `extern "C"` bridge (`*_bridge.h` / `*_bridge.cc`) with `try { ... } catch (...)` firewalls (copying error text out and leaving the `catch` scope before calling `croak()`).
- Never pull C++ template binding headers directly against `perl.h`, and **never** link Abseil (`absl::*`) into dynamically loaded Perl XS `.so`/`.bundle`/`.dll` extensions (Abseil is unsupported in `dlopen`ed DSOs, has no ABI stability, and causes ODR collisions with runtimes like ONNX Runtime, LiteRT, Protobuf, and Arrow).
- Scope `-fvisibility=hidden` strictly to internal helper C/C++ objects/static libs (never XS `CCFLAGS` where it hides `boot_<Module>`).
- Pass `$VERSION` to `XSLoader::load(__PACKAGE__, $VERSION)` and define `sub CLONE_SKIP { 1 }` plus POSIX `getpid()` guards on native handles.

### 2. PDL Conventions & Non-Square Contract Tests
- Use `"ndarray"` (not `"tensor"` or `"piddle"`) in prose, POD, and error messages.
- Document 0-based PDL axis semantics explicitly and note how foreign row-major formats map to PDL column-major views (e.g., row-major `(H, W, C)` → PDL `(C, W, H)`; `(N, C, H, W)` → PDL `(W, H, C, N)`).
- **Always use non-square, non-symmetric test shapes** (e.g., `(3, 2) × (4, 3)`) in `Test::PDL::ML` and I/O round-trip tests so silent transposition bugs cannot hide behind square matrices.
- Reject platform-dependent `PDL_IND` (`indx`) at external fixed-width serialization/FFI boundaries with explicit `->long` (`int32`) or `->longlong` (`int64`) cast hints.
- Use `use PDL::Lite;` (never `use PDL;` or `use PDL::LiteF;`) in OO library modules.

### 3. Low-Precision Dtype Invariants (`bf16`, `f16`, `fp8_e4m3fn`, `int4`)
- Preserve `NaN`/`±Inf` before rounding, implement IEEE 754 round-to-nearest-even and subnormals for `binary16`, decode `0x7F`/`0xFF` as `NaN` in `fp8_e4m3fn`, and guard against PDL `byte` `BAD` sentinel (`0xFF`) collisions.
- Accumulate reductions (`sum`, `mean`, `softmax`, LayerNorm) in `float32`, never directly in `bf16`.
- Read metadata via `$pdl->gethdr` (never `$pdl->hdr`, which auto-vivifies `{}`).

### 4. Tiered Cross-Platform Packaging (`Alien::*`, `.deb`/`.rpm`, macOS, Windows)
- Prefer system packages (`ALIEN_INSTALL_TYPE=system` via `pkg-config` / `$Config{libpth}`) for heavy system-graph libraries (`Arrow`, `XGBoost`, `MLPack`, `FAISS`, `TensorRT`, `LiteRT`), and prebuilt `share` tarballs for self-contained upstream binaries (`LibTorch`, `ONNX Runtime`, `DuckDB`).
- Declare every module used in `Makefile.PL` or `alienfile` in the proper `CONFIGURE_REQUIRES` / `BUILD_REQUIRES` / `TEST_REQUIRES` / `PREREQ_PM` tier, keeping `share`-only deps (`Alien::cmake3`, `Alien::gmake`) inside `share { ... }`.
- Wire `Alien::Build::MM` (`mm_args`, `mm_postamble`, `mm_install`) and test `Alien::*` dists with `Test::Alien`.
- Never rely on `DYLD_LIBRARY_PATH` (stripped by macOS SIP) or runtime `LD_LIBRARY_PATH`; avoid hardcoded `/usr/lib`, `-march=native`, or build-dir `RPATH`/`RUNPATH`.

### 5. Local Quality Checks
Before opening a PR (or pushing to a fork):
```bash
perl Makefile.PL
make -j$(nproc)
prove -j$(nproc) -bv t/
```
Join us in `#pdl` on `irc.perl.org` or [GitHub Discussions](https://github.com/PDLPorters/PDL-ML/discussions).

### Pre-push Checks

Run `git config core.hooksPath /path/to/PDL-ML/dot-git/hooks` in each repository to use the shared hooks. `pre-push` tests a clean checkout of the commit you push:

- The build status job cannot run on forks, and every file in `MANIFEST` exists. Workflows are checked too if `actionlint` is installed.

- The distribution builds and passes its tests.

- The Debian image that CI builds can be built. This needs `podman` or `docker`, and takes about two minutes. Set `PDL_SKIP_DEBIAN=1` to leave it out.

- A push to a PDLPorters branch is refused unless the same commit has passed all of CI on your fork. This covers the systems you do not have, such as Windows and macOS. It needs `gh`. Set `PDL_CI_FORK` if `origin` is not your fork.
