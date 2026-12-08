# Releasing

## Cut a release

1. Make sure `meson.build` `version`, `packaging/rpm/spa-aec-dtln.spec` `Version`,
   `packaging/debian/changelog` and the `pkgver` in `packaging/aur/spa-aec-dtln/PKGBUILD` carry the
   new version (the first job checks all of them plus a `## [<version>]` heading in
   `CHANGELOG.md`), and set the release date in that CHANGELOG heading (it stays `Unreleased`
   until then). The changes must be merged to `main`.
2. Tag the commit on `main` and push the tag: `git tag v0.1.0 && git push origin v0.1.0`. The tag
   must equal `v<meson version>` and its commit must be an ancestor of `origin/main`, or the
   pipeline fails in its first job.
3. `.github/workflows/release.yml` runs and, if every job is green, creates a DRAFT GitHub Release
   with generated notes and all assets (`gh release create --verify-tag --draft`). Review the
   assets and publish the draft by hand.

Only pushed tags publish. A dry run (build and upload workflow artifacts, never a Release): Actions
> release > Run workflow (`workflow_dispatch`, available once the workflow is on the default
branch).

## What the pipeline does

| job | what |
|---|---|
| `source` | checks tag == version, `git archive` source tarball (must contain no model files, must contain `NOTICE`) |
| `models` | once per run: isolated Python 3.12 venv from the hash-pinned `tools/requirements-convert.lock` (pinned uv), `tools/convert_models.py` (pinned upstream commit + sha256 verification), a smoke test that loads each ONNX file and checks its input/output layout and packs the six ONNX files as `spa-aec-dtln-models-<ver>.tar.gz` |
| `deb` | Ubuntu 26.04 and Debian 13 (`debian:trixie`; system ONNX Runtime), Ubuntu 24.04 (bundled official ONNX Runtime 1.32.0, pinned sha256, because 24.04 has no system package), built with `dpkg-buildpackage` from `packaging/debian` |
| `rpm` | Fedora latest, `rpmbuild` with `packaging/rpm/spa-aec-dtln.spec`, system `onnxruntime` |
| `arch` | `makepkg` in an Arch container with `packaging/aur/spa-aec-dtln/PKGBUILD` using local sources |
| `checksums` | `SHA256SUMS` over all assets |
| `release` | pushed `v*` tags only; `contents: write` at job level; `gh release create --verify-tag --draft` |

Every packaging job asserts that the package contains exactly the six expected `dtln_aec_*.onnx`
files and no `.tflite`/`.f32`. All packages are x86_64 (arm64 runners are not used).

## AUR

The recipes live in `packaging/aur/<pkgname>/`. After the release exists:

```
cd packaging/aur/spa-aec-dtln
updpkgsums                          # fills sha256sums for the source and the models tarball
makepkg --printsrcinfo > .SRCINFO
cd ../spa-aec-dtln-bin
updpkgsums                          # checksum of the release's prebuilt .pkg.tar.zst
makepkg --printsrcinfo > .SRCINFO
cd ../spa-aec-dtln-git
makepkg --printsrcinfo > .SRCINFO
```

The release must be **published** first: draft assets are not downloadable, so `updpkgsums` fails.
`spa-aec-dtln-bin` repackages the Arch package built by the `arch` job (bump `pkgver` only); the
three AUR packages conflict with each other.

Then, in a clone of `ssh://aur@aur.archlinux.org/<pkgname>.git`, copy `PKGBUILD` and `.SRCINFO`,
commit and push. `spa-aec-dtln` downloads the source and models tarballs from the GitHub Release
(the repository must be public for that); `spa-aec-dtln-git` converts the models locally in
`prepare()` (needs `uv`). To update, bump `pkgver`, reset `pkgrel=1`, rerun `updpkgsums` and
regenerate `.SRCINFO`. The converter requirements lock (`tools/requirements-convert.lock`) is regenerated with `uv pip compile --python-version 3.12 --generate-hashes tools/requirements-convert.txt -o tools/requirements-convert.lock`. The committed `.SRCINFO` files describe the recipes with `SKIP` checksums.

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
4. Delete the workflow-run artifacts that contain models (Actions > the run > delete artifacts, or `gh api -X DELETE repos/<owner>/<repo>/actions/artifacts/<id>`), since they stay downloadable until they expire.
5. Yank the AUR packages (request deletion or push a version without the models).
