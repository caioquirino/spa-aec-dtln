# Releasing

## Cut a release

1. Make sure `meson.build` `version`, `packaging/rpm/spa-aec-dtln.spec` `Version`,
   `packaging/debian/changelog`, `CHANGELOG.md` and the `pkgver` in `packaging/aur/spa-aec-dtln/PKGBUILD`
   all carry the new version, and the changes are merged to `main`.
2. Tag and push: `git tag v0.1.0 && git push origin v0.1.0`. The tag must equal `v<meson version>`
   or the pipeline fails in its first job.
3. `.github/workflows/release.yml` runs and, if every job is green, creates the GitHub Release with
   generated notes and all assets.

A dry run (build and upload workflow artifacts, no Release): Actions > release > Run workflow with
`dry_run` left on (default). Note that GitHub only offers `workflow_dispatch` for workflows that
exist on the default branch.

## What the pipeline does

| job | what |
|---|---|
| `source` | checks tag == version, `git archive` source tarball (must contain no model files, must contain `NOTICE`) |
| `models` | once per run: isolated Python 3.12 venv, `tools/convert_models.py` (pinned upstream commit + sha256 verification) and packs the six ONNX files as `spa-aec-dtln-models-<ver>.tar.gz` |
| `deb` | Ubuntu 26.04 and Debian 13 (system ONNX Runtime), Ubuntu 24.04 (bundled official ONNX Runtime 1.32.0, pinned sha256, because 24.04 has no system package), built with `dpkg-buildpackage` from `packaging/debian` |
| `rpm` | Fedora latest, `rpmbuild` with `packaging/rpm/spa-aec-dtln.spec`, system `onnxruntime` |
| `arch` | `makepkg` in an Arch container with `packaging/aur/spa-aec-dtln/PKGBUILD` using local sources |
| `checksums` | `SHA256SUMS` over all assets |
| `release` | tag pushes (or non-dry `workflow_dispatch`) only; `contents: write` at job level; `gh release create` |

Every packaging job asserts that the package contains exactly the six expected `dtln_aec_*.onnx`
files and no `.tflite`/`.f32`. All packages are x86_64 (arm64 runners are not used).

## AUR

The recipes live in `packaging/aur/<pkgname>/`. After the release exists:

```
cd packaging/aur/spa-aec-dtln
updpkgsums                          # fills sha256sums for the source and the models tarball
makepkg --printsrcinfo > .SRCINFO
cd ../spa-aec-dtln-git
makepkg --printsrcinfo > .SRCINFO
```

Then, in a clone of `ssh://aur@aur.archlinux.org/<pkgname>.git`, copy `PKGBUILD` and `.SRCINFO`,
commit and push. `spa-aec-dtln` downloads the source and models tarballs from the GitHub Release
(the repository must be public for that); `spa-aec-dtln-git` converts the models locally in
`prepare()` (needs `uv`). To update, bump `pkgver`, reset `pkgrel=1`, rerun `updpkgsums` and
regenerate `.SRCINFO`. The committed `.SRCINFO` files describe the recipes with `SKIP` checksums.

## Weights licence (unresolved)

The models are shipped converted from DTLN-aec (Westhausen and Meyer, MIT for the code); the
licence of the weights themselves is unconfirmed. See `docs/licence-question.md` (asked
2026-12-08, awaiting reply; shipping meanwhile at the maintainer's decision) and `NOTICE`.

### If the upstream author objects

1. Remove the `models` job from `release.yml` and the models inputs of the packaging jobs; the
   assertion then becomes "no `.onnx` at all".
2. Set the `install_models` default to `false` in `meson_options.txt`; drop `models` from the
   PKGBUILD sources and spec/debian packaging, and point the package descriptions at
   `spa-aec-dtln-install-models`.
3. Delete the release assets that contain models (packages and `spa-aec-dtln-models-*`), and
   publish a corrected release.
4. Yank the AUR packages (request deletion or push a version without the models).
