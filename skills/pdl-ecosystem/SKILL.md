---
name: pdl-ecosystem
description: >-
  Develop, harden, test, and maintain PDL (Perl Data Language) and PDLPorters
  ecosystem distributions (PDL::IO::*, PDL::ML::*, Alien::*). Use when writing
  or reviewing PDL XS/C/C++/Pure-Perl bindings, Makefile.PL, POD, tests,
  Alien::Build wrappers, or PDL satellite GitHub Actions CI workflows.
---

# PDL Ecosystem Development & Maintenance Skill

Encodes `PDLPorters` technical standards (`PDLPorters/pdl#562`, `#572`, `PDL::ML`
RFC) and satellite repository conventions.

## 0. Git Push, Fork, and PR Discipline

1. **Develop and validate on your fork first:** Do all development, `Changes`
   stamping, version bumps, and full CI validation on your fork before pushing
   or opening a PR against `PDLPorters/*`. Every push to `PDLPorters/*` fires
   commit and CI notifications into `#pdl` IRC (`-pdl-commits:#pdl-`).
2. **Linear history on `PDLPorters/*` — rebase, never merge `upstream/main`:**
   When syncing a fork branch with `upstream/main` (or `upstream/master`)
   before pushing or opening a PR to `PDLPorters/*`, always `git rebase
   upstream/main` instead of `git merge upstream/main`.
3. **Avoid bulk multi-PRs for routine version bumps:** Validate release commits
   on your fork first, then push the single rebased linear commit directly once
   approved rather than opening bulk version-bump PRs.
4. **Keep PRs small, single-scope, and separate Perl APIs from XS/C bridges:**
   Submit public Perl API changes in focused, easily reviewable PRs separate
   from large XS/C bridge implementations, and never mix unrelated subsystems.
5. **No hook-only / no-op PRs (`PDLPorters/pdl#578` lesson):** Never open a PR
   that introduces a new hook, interface, or abstraction (e.g., `try_fuse()`)
   without shipping at least one real built-in implementation/consumer and real
   tests in the same PR. When pushing review fixes to an open PR, post a
   concise comment noting the new SHA and what changed, and leave review
   threads for the reviewer to mark as resolved.
6. **No version bumps in feature/fix PRs:** Keep version bumps and release
   `Changes` stanzas for release-time commits rather than feature-PR noise.
7. **Audit diffs, `Changes`, and POD before presenting a PR:** Ensure `Changes`
   accurately describes the actual diff (no vague filler), and document every
   new public behaviour (`->hdr`, env vars, options) in POD.
8. **CPAN / PAUSE upload pacing & namespace checks:**
   - Phase bulk uploads by dependency tier (`Alien-*` and `PDL-ML` first, then
     downstream `PDL-IO-*` / `PDL-ML-*`) and upload no more than 10 packages
     every 5 minutes.
   - Check `https://www.cpan.org/modules/06perms.txt` case-insensitively before
     naming any new distribution.
   - Verify that a `.pm` file actually declares `package <Dist::Name>;`
     matching `NAME` in `Makefile.PL` so PAUSE does not reject indexing with
     `missing permissions on distname package`.

## 1. `Makefile.PL` & Build Hygiene

1. **Hard-fail on missing native dependencies:** Always `die` with a clear
   diagnostic message when a required C/C++ header, library, or `pkg-config`
   package is missing. Never `exit 0` (silently skipping misleads CPAN Testers
   and CI).
2. **Preserve quotes in `PDL_INCLUDE()`:** Never strip `"` from
   `PDL::Core::Dev::PDL_INCLUDE()`. Quotes are required for paths with spaces.
3. **Pure-XS distributions:** Use `XSMULTI => 1` in `WriteMakefile` so `.pm`
   and `.xs` live together under `lib/`.
4. **C++ bindings:** Hard-depend on `ExtUtils::CppGuess` in `CONFIGURE_REQUIRES`
   and `use ExtUtils::CppGuess;` unconditionally in `Makefile.PL`. Use
   `$guess->makemaker_options()->{CCFLAGS}`.
5. **`META_MERGE`:** Use `'meta-spec' => { version => 2 }` with `repository`
   (`type => 'git'`, `url => 'https://github.com/PDLPorters/<Dist-Dir>.git'`,
   `web => 'https://github.com/PDLPorters/<Dist-Dir>'`) and `bugtracker`
   formatted as `{ web => 'https://github.com/PDLPorters/<Dist-Dir>/issues' }`.
6. **Pure-Perl `pdldoc` registration:** Pure-Perl `PDL::*` distributions must
   declare `'PDL' => '2.093'` in `CONFIGURE_REQUIRES` and register with `pdldoc`
   in `MY::postamble` via `PDL::Core::Dev::pdldoc_add()` (guarded with
   `PDL::Core::Dev->can('pdldoc_add')` for `PDL 2.093`–`2.104` compatibility).
7. **Minimum `PDL` floor:** Standardize on `'PDL' => '2.093'` across `PDL::ML`
   and `PDL::IO` distributions.
8. **`Alien::cmake3` scoping:** Keep `requires 'Alien::cmake3'` strictly inside
   `share { ... }` in `alienfile` — never in unconditional `BUILD_REQUIRES` or
   `system`-mode CI `dist-perl-deps-configure`.
9. **No skip guards in `t/` & no `Test::PDL` in `TEST_REQUIRES`:** Backends
   `use Test::PDL::ML;` directly without skip guards (`Makefile.PL` already
   `die`s when native deps are missing). Avoid `Test::PDL` in `TEST_REQUIRES`
   (triggers a full CPAN `PDL` upgrade on older distros); use a minimal local
   `is_pdl` helper in `t/`. Omit `DISTNAME` in `Makefile.PL` (derived
   automatically from `NAME`).
10. **`PDL::IO::*` `->hdr` metadata & `Storable` `badflag`:** Populate
    `$pdl->hdr` as `{ name => $name, format => $fmt, meta => \%file_meta }`
    with no leading `_` prefixes, shallow-copied per ndarray. `PDL::IO::Storable`
    preserves `badvalue` sentinels but strips `badflag` on `thaw` — explicitly
    restore `$pdl->badflag(1)` before passing thawed nullable ndarrays to
    `PDL::IO::Arrow`.
11. **OO wrappers & dtype promotion:** In OO wrapper packages, `use PDL::Lite;`
    (not `PDL::LiteF`, which exports `zeroes`/`ones`/`sum` and collides with
    methods) and call constructors as class methods. PDL scalar multiplication
    promotes `float` to `double` — cast back with `->float` for strict-dtype
    engines (`ONNX`). Name wrapped XS symbols `_xs_<name>` with a standard Perl
    `sub <name>` rather than `no warnings 'redefine'`.

## 2. `PDL::PP`, XS / C++ & Engine API Best Practices

- **Prefer `PDL::PP` `$P(...)` over raw XS `PDL->make_physical(p)`:** Use
  `PDL::PP` for physicalisation, broadcasting, and type dispatch; re-run
  `perl Makefile.PL` after adding any new `pp_def` so build/export metadata
  regenerates.
- **`PDL::PP` math macros & real-only floats:** Never call `expl()`
  unconditionally in `PDL::PP` loops (forces 80-bit x87 on `float`/`double`);
  use `$TFDE(expf,exp,expl)`. For ordered real-float ops, define
  `my $RF = [(grep $_ ne 'D', @$F), 'D'];` instead of `$AF`. Loop
  `HandleBad => 1` tests across all 3 real-float types (`float`, `double`,
  `ldouble`) × both non-bad and bad-value paths.
- **Dynamic-type buffer construction:** Prefer `PDL->new_around_datasv` in Perl
  over `get_dataref` or hand-rolled allocation boilerplate.
- **Type-mapping functions:** Name them `pdl2<engine>_type` and
  `<engine>2pdl_type`, using a Perl hash lookup rather than a C `strcmp`
  if-ladder.
- **Engine runtime & offline tests:** Load GPU/thread-pool engines (`TensorRT`,
  `LibTorch` CUDA, `ONNX`) *after* `fork()` in multi-process servers. Keep `t/`
  offline via `file://` URIs in `PDL::ML->load(\@uris, %opts)`.
- **Versioning & naming:** Use 3-decimal-place versions (`0.011`, `0.012`, ...)
  and run new `PDL::*` names past `#pdl` / `PDLPorters` before PAUSE upload.

## 3. Documentation & Testing

- **`=head1 TYPES`:** Document supported PDL data types in POD, and explicitly
  explain *why* if a backend is real-only (no complex).
- **Tutorial-driven examples & tests:** Ground `SYNOPSIS`, `EXAMPLES`, and tests
  in the underlying native library's official tutorials and real end-to-end
  workflows.
- **Disconfirmation bias:** Actively test error paths — unsupported PDL types,
  dimension mismatches, empty ndarrays, corrupt inputs, `NaN`/`Inf`.
- **Parallel safety:** Use `File::Temp` or `File::Path::make_path` (never bare
  `mkdir 'tmp'`). Run `make -j$(nproc)` and `prove -j$(nproc) -bv -It/lib t/`.

## 4. PDL Satellite GitHub Actions CI

- Use `PDLPorters/devops/github-actions/ci-dist@master`,
  `install-dep-pdl-dep@master`, and `irc-notifications@master`.
- Encapsulate Linux (`apt-get`), macOS (`brew`), and Windows (`vcpkg`/MSYS2)
  system-package installation in reusable `PDLPorters/devops`
  `install-dep-<thing>` actions.
- License `PDLPorters` distributions under `perl_5` ("the same terms as Perl
  itself"), ship a root `LICENSE` file, keep `MANIFEST` and `MANIFEST.SKIP` up
  to date, and never track generated `.bs`/`.c`/`.o`/`.xsc` build artifacts.
- Use `branches: ['**']` under `on.push` so slash-prefixed branches trigger CI.
- On macOS, discover Homebrew paths dynamically via `brew --prefix` (never
  hardcode `/opt/homebrew/include` or `/opt/homebrew/lib`), and build/test PDL
  XS with Homebrew Perl (`/opt/homebrew/bin/perl`) rather than Apple's
  `/usr/bin/perl`.

## 5. `Alien::*` Wrappers

- Separate native C/C++ library provisioning into `Alien::<Lib>` using
  `Alien::Build` (`PkgConfig` probe + `Build::CMake` / `Build::Autoconf` share
  fallback) and `Test::Alien` (`xs_ok` / `ffi_ok`).
- Keep `PkgConfig` and system package-manager probing in `alienfile`; guard
  `plugin 'PkgConfig' => '<lib>'` with `system('pkg-config', '--exists', '<lib>') == 0`
  when Homebrew bottles omit `.pc` files.
- Open-source `Alien::*` dists not packaged in OS repos should implement a
  `share { ... }` block; prefer `cmake --install` over manual copy loops when
  upstream CMake supports install targets.
- Document every environment variable consulted by `alienfile` or `Makefile.PL`
  in POD and `README.md`.

## 6. Public RFC Authoring Rules

Before publishing any `PDLPorters` RFC for `#pdl` review:

1. **Conceptual altitude first:** Keep the public RFC focused on package names,
   unified API, supported dtypes, and phased delivery; move low-level
   C/XS/`Makefile.PL`/CI minutiae into a separate companion `*-impl-notes-v1.md`.
2. **Concise Perl examples:** Illustrate the unified API with runnable-style
   Perl example code that makes domain concepts self-explanatory.
3. **One unified API, flag backend-only differences:** Derive a single API
   across concrete backends and explicitly flag only differences that cannot be
   hidden behind the common interface.
4. **Single rolling home for API contract tests (`Test::PDL::ML`):** Place
   `is_*_compliant` contract tests in `Test::PDL::ML` (versioned via
   `TEST_REQUIRES`) rather than proliferating `Test::PDL::*` modules; let
   interfaces discover installed backends dynamically (`PDL::Doc`-style) so
   backends do not depend on the interface.
5. **Delegate GPU/DLPack to `PDL::ML::NDArray`:** Do not duplicate GPU buffer
   or DLPack mechanics in sibling RFCs; state only what API extensions
   `PDL::ML::NDArray` needs.
6. **PDL terminology & type hygiene:** Reject `PDL_IND` (`indx`) at
   interchange/serialization boundaries (cast to `long`/`longlong`); use
   `"ndarray"` (not `"tensor"`) in prose; clarify `"PDL column-major"` inline
   as *"dim 0 fastest-varying / stride-1"*; state `PDL::PP`-first rationale
   whenever XS is needed; pick a single invocant convention.
7. **Zero filler, hyperbole, or premature claims:** Avoid vague or hyperbolic
   terms (`clean`, `facade` — use `interface`, `usable today` for unimplemented
   designs) and resolve uncertainty rather than hedging.
8. **Reproducible benchmarks:** Always include public-safe, pluggable benchmark
   scripts (zero private IPs/hostnames) alongside published benchmark results.
9. **Idiomatic Perl resource & API design:** Rely on standard Perl `DESTROY`
   (`undef $obj` when done) rather than explicit `->destroy` methods, and
   prefer explicit parameters over closures in public APIs.
