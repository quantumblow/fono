# 0045 — The minimal runtime is built from a pinned onnxruntime source mirror

- Status: accepted
- Date: 2026-12-02
- Related: 0022 (binary size budget), 0032 (ONNX Runtime), 0033 (voice
  assets), 0044 (Chinese pinyin front end)

## Context

Shipping Kokoro `v1.1-zh` required a minimal-runtime rebuild. The Chinese
int8 export is not operator-identical to v1.0: it uses `DequantizeLinear(13)`,
`ConcatFromSequence`, `SequenceAt`, `SequenceEmpty`, `SequenceInsert`,
`SplitToSequence`, `TopK(11)`, `Loop(16)`, `ScatterElements(16)`,
`RandomUniformLike(1)`, and newer-type `If`/`Identity`/`ScatterND`. The
previously shipped `libonnxruntime.a` rejects the model with
`Could not find an implementation for DequantizeLinear(13)`.

`scripts/build-onnxruntime-minimal.sh` builds that library from source, and
the `fono-voice` workflow runs it for every target triple. Until November 2026
it cloned `https://github.com/microsoft/onnxruntime.git`. Microsoft deleted
that repository (and its related repositories) on 2026-11-18; the URL and its
release archives return 404. A source build therefore has no upstream to
clone, on a developer machine or on a GitHub-hosted runner.

## Decision

**Build from a pinned commit on the surviving public mirror, and publish the
resulting libraries with SHA-256 pins.**

1. `scripts/build-onnxruntime-minimal.sh` defaults `ORT_REPO_URL` to
   `https://github.com/syntax-syndicate/onnxruntime.git` and `ORT_COMMIT` to
   `058787ceead760166e3c50a0a4cba8a833a6f53f` — the commit for tag `v1.24.2`
   on that mirror. After clone/fetch it verifies `git rev-parse HEAD` against
   `ORT_COMMIT` and refuses to build a moved tag. Both variables can be
   overridden for another copy of the same source.
2. The `build-onnxruntime` workflow clones the same mirror. It also drops the
   repository-scoped checkout token before cloning: the token makes GitHub
   ask for credentials on the public mirror.
3. The unioned `onnxruntime/ops.config` (every shipped model, including the
   Chinese Kokoro graph) drives a rebuilt library per triple. The produced
   archives are published to the `onnxruntime-1.24.2` release and every
   `scripts/fetch-onnxruntime.sh` row is re-pinned to the extracted library's
   SHA-256.
4. Linux x86_64/aarch64 and Windows were rebuilt in this pass. The macOS rows
   still point at the previous library until those runners are available; that
   is a completeness gap, not a different decision.

The commit pin protects the build; the published library's SHA-256 protects
users. Neither depends on the mirror staying online for an already-built
release.

## Alternatives rejected

- **Ship the full prebuilt onnxruntime.** It supports the operators, but the
  binary grows well past the 28 MiB budget in ADR 0022.
- **Take a library from NuGet/PyPI.** Those packages ship prebuilt binaries,
  not the source tree the minimal build needs; a reduced build cannot be
  produced from them.
- **Vendor the source in `fono-voice`.** Hundreds of megabytes of third-party
  code in a release-asset repository, with its own update and licence burden.
- **Use `model_fp16.onnx` instead.** It needs the same new operators and its
  converted `.ort` is 301 MB versus 119.7 MB for the int8 graph.
- **Wait for Microsoft to restore the repository.** No timeline, and the
  Chinese model is otherwise ready.

## Consequences

- The build pipeline trusts a third-party mirror of ONNX Runtime for future
  rebuilds. Mitigations: a full commit pin (not a tag), a checkout check, the
  unioned operator config in this repository, and SHA-256 pins on every
  published library.
- If the mirror disappears, already-published libraries keep working. A future
  rebuild needs another copy of the same commit; `ORT_REPO_URL` exists for
  that.
- macOS Chinese synthesis stays broken until its two libraries are rebuilt and
  re-pinned. English and Piper voices are unaffected.
