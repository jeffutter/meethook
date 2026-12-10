{
  description = "meethook - local meeting recorder + transcriber (record on macOS Apple Silicon; transcribe on macOS and Linux)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    rust-overlay.url = "github:oxalica/rust-overlay";
    crane.url = "github:ipetkov/crane";
  };

  # DevShells are the primary output, and the whole reason native inputs are wired up at
  # all: a single `nix develop` gives a shell whose PATH carries the exact toolchain the
  # project builds with. The `packages.meethook` output below rides on that same wiring --
  # it exists so the CD workflow (and `nix run`/`nix profile install`) has a build of the
  # binary whose dynamic libraries (onnxruntime) actually resolve,
  # which a plain `cargo build` on a bare GitHub Actions runner cannot give it.
  #
  # The speech-recognition / speaker-diarization model weights are still deliberately kept OUT of the
  # Nix closure regardless: they are large, license-restricted artifacts that the app
  # downloads on first use into ~/.cache/meethook/models/, and that stays true whether the
  # binary itself came from `cargo build` or `nix build`.
  outputs = { self, nixpkgs, rust-overlay, crane }:
    let
      # The two supported systems, named explicitly: Apple Silicon hosts the
      # record crate's Apple frameworks, and x86_64 Linux gets the transcribe-
      # only toolchain. Each shell builds for its own machine; cross-compiling
      # between the two stays out of scope. (A host-derived list is impossible:
      # builtins.currentSystem is unavailable in pure flake evaluation.)
      systems = [ "aarch64-darwin" "x86_64-linux" ];

      forSystem = system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ (import rust-overlay) ];
          };

          isMacos = system == "aarch64-darwin";


          # rust-overlay names targets by triple; the two supported systems map
          # to different ones, and naming both keeps the toolchain honest about
          # where it runs. An unsupported host system fails loudly here rather
          # than getting a silently wrong target.
          rustTarget = nixpkgs.lib.getAttr system {
            "aarch64-darwin" = "aarch64-apple-darwin";
            "x86_64-linux" = "x86_64-unknown-linux-gnu";
          };

          rustToolchain = pkgs.rust-bin.stable.latest.default.override {
            extensions = [ "rust-src" "rust-analyzer" "clippy" "rustfmt" ];
            targets = [ rustTarget ];
          };

          # Shared between the devShell and the `meethook` package build below, so a build
          # library gains exactly the same native dependencies a `nix develop` shell does --
          # neither can silently drift out of step with the other.

          commonEnv = {
            # bindgen invokes libclang directly, outside the cc wrapper that would otherwise
            # supply the SDK, so the system headers have to be pointed at by hand.
            LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
          }
          # nix develop does not set LD_LIBRARY_PATH, and off macOS the ELF binaries need it
          # twice over: the test binaries link libonnxruntime dynamically, and the statically
          # linked transcribe.cpp (ggml) pulls in libstdc++.so.6. On macOS dyld resolves the .dylibs by
          # absolute install name, so nothing is needed.
          // nixpkgs.lib.optionalAttrs (!isMacos) {
            # The hyphen in the package name keeps it out of plain attribute syntax, so the
            # reference is bound here rather than inlined into the string below.
            LD_LIBRARY_PATH =
              let gccRuntime = pkgs."gcc-unwrapped".lib; in
              "${pkgs.onnxruntime}/lib:${gccRuntime}/lib";
          }
          // nixpkgs.lib.optionalAttrs isMacos {
            # bindgen invokes libclang directly, bypassing the cc-wrapper that would
            # otherwise supply `-isysroot` itself, so it has to be pointed at the SDK
            # by hand -- but `${pkgs.apple-sdk_26}` is only the *package* root
            # (`.../apple-sdk-26.5`), which has no `usr/include` of its own. The SDK
            # proper -- `usr/include`, the framework directories, all of it -- lives
            # nested inside at `Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk`;
            # that's the exact path apple-sdk_26's own setup-hook exports as
            # `SDKROOT` for every C/C++ compile the wrapped `cc` runs. A previous
            # version of this line passed the bare package root, which silently
            # isysroot'd into a directory with no SDK content at all -- clang doesn't
            # error on that, it just resolves `<isysroot>/usr/include` to nothing and
            # silently falls back to whatever clang can still find without it -- which
            # is what actually produced the "unknown type name 'size_t'" / undeclared
            # `FP_NAN` family / "reference to unresolved using declaration" failures:
            # without real SDK headers, libc++'s `<cstddef>`/`<cstring>`/`<cmath>`
            # wrappers can't find the real C library declarations they're supposed to
            # layer on top of. Confirmed by replaying bindgen's exact clang_args
            # through `clang -fsyntax-only` against a C++ wrapper header (at the time
            # webrtc-audio-processing-sys's, since removed): the bare package root reproduces the failure
            # reliably, and the corrected, SDKROOT-matching path fixes it reliably.
            BINDGEN_EXTRA_CLANG_ARGS = "-isysroot ${pkgs.apple-sdk_26}/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk";
          };

          # AEC3 comes from the pure-Rust `sonora` crate, so it adds nothing here.
          commonBuildInputs =
            [ pkgs.onnxruntime ]
            ++ nixpkgs.lib.optionals isMacos [
              # Frameworks live outside the Nix store, so the SDK has to be on
              # the search path explicitly.
              pkgs.apple-sdk_26
            ];

          # The dev shell's build inputs. On macOS it has no onnxruntime on purpose: `ort-sys` tries
          # pkg-config first and only downloads its prebuilt, statically linked ONNX Runtime when
          # the probe finds nothing, and a static runtime is what lets the macOS release be one
          # file with no /nix/store libraries in it (the release tarballs are built in this shell;
          # see the `ort` entry in Cargo.toml). The sandboxed `nix build` below keeps onnxruntime: it has no network, so
          # it needs the probe to succeed. Linux keeps it in both: its CI and tests link the nix
          # library dynamically, which is unchanged.
          devShellBuildInputs =
            if isMacos
            then builtins.filter (input: input != pkgs.onnxruntime) commonBuildInputs
            else commonBuildInputs;

          # ort-sys probes pkg-config for libonnxruntime at build time; the pkg-config
          # wrapper mkShell (or crane's build) generates from buildInputs is what makes the
          # probe find it.
          commonNativeBuildInputs = [
            pkgs.cmake
            pkgs.pkg-config
          ];

          craneLib = crane.mkLib pkgs;

          # macOS only: an `xcrun` that finds the host Xcode's Metal compiler, which ggml's CMake
          # build (inside `transcribe-cpp-sys`) needs to compile its Metal kernels. Used by the dev
          # shell and the unsandboxed macOS package below, which can reach the host Xcode. See
          # nix/xcrun-metal-shim.sh.
          xcrunMetalShim = pkgs.writeScriptBin "xcrun" (builtins.readFile ./nix/xcrun-metal-shim.sh);

          # Single source of truth for the package version -- read from the root workspace's
          # [workspace.package] table, which every crate here inherits via
          # `version.workspace = true` (see Cargo.toml), so the flake never drifts out of sync
          # with `cargo`. Reading it from a member crate's own manifest instead would hand
          # `builtins.fromTOML` the literal `{ workspace = true }` table rather than a string:
          # that inheritance is Cargo's own manifest resolution, which a bare TOML parse here
          # cannot follow.
          version = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package.version;

          # The whole repository, not just crates/meethook: the `meethook` binary pulls in
          # meethook-record (macOS only, target-gated) via a path dependency that roots its
          # own workspace one directory over, and crane needs that source on disk to resolve
          # it exactly as a local `cargo build --workspace` already does.
          src = nixpkgs.lib.cleanSourceWith { src = craneLib.path ./.; };

          # One package on every platform. On macOS it compiles ggml's Metal kernels with the host
          # Xcode's Metal Toolchain, which a sandboxed build cannot reach, so it sets `__noChroot`:
          # it builds where nix's `sandbox` is `false` (the macOS default) or `relaxed`, and Nix
          # refuses it where `sandbox = true`. Elsewhere it is sandboxed.
          commonArgs = {
            inherit src;
            buildInputs = commonBuildInputs;
            nativeBuildInputs = commonNativeBuildInputs;
            cargoExtraArgs = "--locked";
          }
          // commonEnv
          // nixpkgs.lib.optionalAttrs isMacos {
            __noChroot = true;
            # Ahead of nix's xcrun stub, so the ggml build can compile Metal; see the definition.
            preBuild = ''
              export PATH="${xcrunMetalShim}/bin:$PATH"
            '';
          };

          # version is deliberately NOT the release version here: buildDepsOnly's output only
          # depends on Cargo.lock, but Nix hashes a derivation's name (pname-version) into its
          # store path, so tying this to the release version would invalidate the deps cache
          # on every release even when no dependency actually changed.
          # On macOS the package builds in one derivation: unsandboxed builds run in a random
          # directory, and the CMake output of the native crates does not survive the move to a
          # second one.
          cargoArtifacts =
            if isMacos then null
            else craneLib.buildDepsOnly (
              commonArgs // { pname = "meethook-workspace"; version = "deps"; }
            );

          # doCheck is off: CI's `test` job already runs the full suite via `cargo nextest`
          # on every push, including the AEC3/onnxruntime fixtures that a Nix build
          # sandbox has no useful way to exercise. Re-running it inside crane's checkPhase
          # would be redundant at best.
          meethook = craneLib.buildPackage (
            commonArgs
            // {
              inherit cargoArtifacts version;
              pname = "meethook";
              cargoExtraArgs = "--locked --bin meethook";
              doCheck = false;
            }
          );

          # macOS only: the menu bar recorder as `Meethook.app`, so it has its own identity for
          # the microphone, calendar and screen-capture permission prompts instead of borrowing
          # the terminal's.
          #
          # `meethook-app` installs the release zip that CD built and signed with the project's
          # self-signed certificate (scripts/sign-app.sh). macOS ties permission grants to the
          # designated requirement, which for that signature is the bundle id plus the
          # certificate, the same for every release, so grants survive updates. A Nix build
          # cannot sign: it has no access to the private key. So the flake only downloads the
          # signed zip, and `dontStrip`/`dontFixup` keep Nix from touching the sealed bundle.
          #
          # nix/app-release.json holds the zip's URL and hash. The hash does not exist until the
          # tag has been built, so CD's `pin-app` job commits it on top of the tagged commit and
          # tags that vX.Y.Z-nix; pin home-manager to that tag (README, "Releasing"). main keeps
          # an empty `hash` on purpose, so `meethook-app` does not build there.
          #
          # `meethook-app-unsigned` is the local build: ad-hoc signed, which macOS identifies by
          # the hash of this build, so grants must be repeated after every update. It is unsandboxed
          # like the `meethook` package, and uses Apple's /usr/bin/codesign, which a sandboxed
          # build cannot reach.
          appRelease = builtins.fromJSON (builtins.readFile ./nix/app-release.json);
          appPinned = appRelease.hash != "";
          meethook-app =
            if appPinned then
              pkgs.stdenvNoCC.mkDerivation {
                pname = "Meethook.app";
                version = appRelease.version;
                src = pkgs.fetchzip {
                  url = appRelease.url;
                  hash = appRelease.hash;
                  stripRoot = false;
                };
                dontConfigure = true;
                dontBuild = true;
                dontStrip = true;
                dontFixup = true;
                dontPatchShebangs = true;
                installPhase = ''
                  mkdir -p "$out/Applications"
                  cp -R Meethook.app "$out/Applications/Meethook.app"
                  # The CLI is the bundle's own executable, so one signed binary serves both. The
                  # symlink sits outside the sealed bundle and does not touch the signature.
                  mkdir -p "$out/bin"
                  ln -s "$out/Applications/Meethook.app/Contents/MacOS/meethook" "$out/bin/meethook"
                '';
              }
            else
              pkgs.runCommand "Meethook.app-not-pinned" { } ''
                echo "nix/app-release.json has no hash: no signed Meethook.app release has been pinned yet." >&2
                echo "Use .#meethook-app-unsigned, or a vX.Y.Z-nix tag." >&2
                exit 1
              '';
          meethook-app-unsigned = pkgs.runCommand "Meethook.app"
            { __noChroot = true; }
            ''
              mkdir -p "$out/Applications"
              INFO_PLIST_TEMPLATE=${./nix/Info.plist.in} bash ${./scripts/bundle-app.sh} ${meethook}/bin/meethook ${version} "$out/Applications"
              /usr/bin/codesign --force --deep --sign - "$out/Applications/Meethook.app"
              mkdir -p "$out/bin"
              ln -s "$out/Applications/Meethook.app/Contents/MacOS/meethook" "$out/bin/meethook"
            '';
        in
        {
          devShell = pkgs.mkShell {
            name = "meethook";

            packages = [
              rustToolchain
              pkgs.lefthook
              pkgs.cargo-audit
              # scripts/gen_licenses.py: THIRD_PARTY_LICENSES.md, the notices `meethook licenses` prints.
              pkgs.cargo-about
              pkgs.cargo-outdated
              # The pre-push test gate runs the suite through nextest, which
              # isolates each test binary and reports failures without the
              # panic-aborts the rest of the suite that cargo test does.
              pkgs.cargo-nextest
              pkgs.cargo-release
            ];

            env = commonEnv;
            buildInputs = devShellBuildInputs;
            nativeBuildInputs = commonNativeBuildInputs;

            shellHook = nixpkgs.lib.optionalString isMacos ''
              # Ahead of nix's xcrun stub, so the ggml build can compile Metal; see the definition.
              export PATH="${xcrunMetalShim}/bin:$PATH"
            '' + ''
              # Rewrites .git/hooks/{pre-commit,pre-push} from lefthook.yml.
              # Idempotent and safe to re-run on every activation.
              lefthook install > /dev/null
              echo "meethook devShell: $(rustc --version)"
            '';
          };

          inherit meethook;
        } // nixpkgs.lib.optionalAttrs isMacos {
          inherit meethook-app meethook-app-unsigned;
        } // {
          formatter = pkgs.nixpkgs-fmt;
        };

      envs = nixpkgs.lib.genAttrs systems forSystem;
    in
    {
      devShells = nixpkgs.lib.genAttrs systems (system: { default = envs.${system}.devShell; });
      packages = nixpkgs.lib.genAttrs systems (system: {
        default = envs.${system}.meethook;
        inherit (envs.${system}) meethook;
      } // nixpkgs.lib.optionalAttrs (envs.${system} ? meethook-app) {
        inherit (envs.${system}) meethook-app meethook-app-unsigned;
      });
      formatter = nixpkgs.lib.genAttrs systems (system: envs.${system}.formatter);
    };
}
