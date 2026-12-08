---
name: release
description: Prepare and cut a spa-aec-dtln release. Collects commits since the last tag, groups them into a Keep a Changelog entry, proposes the next semver version, bumps every versioned file (meson, deb, rpm, AUR, CHANGELOG), verifies, and drives tag, draft or direct release and AUR steps. Use when the user says "release", "cut a release", "bump the version" or "prepare vX.Y.Z".
---

# Release spa-aec-dtln

Run from the repo root on a clean `main` that matches `origin/main`. Background: `docs/RELEASING.md`
(pipeline jobs, AUR, weights-licence checklist). This skill automates the preparation; the user
decides at every outward-facing step.

## Hard rules

- Never push, tag, publish a Release, or touch the AUR without the user's explicit yes at that step.
  Each of those is its own question; approval of one does not cover the next.
- Keep the remote on SSH (`git@github.com:caioquirino/spa-aec-dtln.git`); HTTPS pushes of workflow
  files are rejected.
- Never run `sudo`. Never print environment variables or test logs (`build/meson-logs/testlog.txt`
  can contain tokens). Never commit model files or audio.
- Do not hand-edit anything the pipeline checks inconsistently: all version files must carry the
  same version (step 4), or the release workflow's first job fails.

## 1. Preflight

```bash
git fetch --tags origin
git status --short                  # must be empty
git branch --show-current           # must be main
git rev-list --left-right --count origin/main...HEAD   # must be "0 0"
git describe --tags --abbrev=0 2>/dev/null || echo "no tags yet"
packaging/ci/version.sh             # current version in meson.build
```

Stop and tell the user if the tree is dirty, not on `main`, or out of sync. Also check the latest CI
run on `main` is green: `gh run list --branch main --limit 3`.

## 2. Collect changes

`LAST` = the last tag, or the root commit when no tag exists (first release, `v0.1.0`).

```bash
LAST=$(git describe --tags --abbrev=0 2>/dev/null || git rev-list --max-parents=0 HEAD)
git log --no-merges --format='%h %s' "$LAST"..HEAD
git diff --stat "$LAST"..HEAD -- . ':!docs' ':!*.md' | tail -n 20
```

For merge commits from PRs (`Merge pull request #N from ...`) use the PR title:
`git log --merges --format='%s' "$LAST"..HEAD`, and `gh pr view N --json title,author` if needed.

Group each change by what the user of the plugin sees, not by file:

| Keep a Changelog section | Typical commits |
|---|---|
| Added | `feat:`, new option, new package target, new platform |
| Changed | behaviour change, defaults, dependency bumps, packaging changes |
| Fixed | `fix:`, crashes, wrong output, packaging breakage |
| Security | anything touching supply chain, hardening, vulnerability fixes |
| Removed / Deprecated | dropped options, platforms |

Skip noise: pure CI tweaks, refactors with no behaviour change, typo fixes, docs-only changes (keep
a docs change only if users would care, e.g. a new setup guide). Merge related commits into one
bullet; write bullets in plain language, one line each (wrap at ~100 columns), no commit hashes.
Carry forward the `### Notes` section (e.g. the weights-licence status) only while it is still true;
ask the user if unsure.

## 3. Propose the version

Semver, applied to the current `meson.build` version:

- Breaking change to the plugin factory, config keys (`dtln.*`), model file layout or install paths
  → **major** (while `0.x`: bump **minor** and say it is breaking).
- Anything under Added, or a user-visible Changed → **minor** (while `0.x`: still minor).
- Only Fixed / Security / packaging-only → **patch**.
- First release with no tag: the version already in `meson.build` (`0.1.0`) unless the user says
  otherwise.

Present: the proposed version with the one-line reason, the drafted CHANGELOG section, and the
list of skipped commits. Ask the user to confirm or override the version and wording
(AskUserQuestion with the proposed version first). Do not edit files before this is confirmed.

## 4. Bump every versioned file

`V` = confirmed version (no leading `v`). Dates: today's date from `date`.

| File | Change |
|---|---|
| `meson.build` | `version: 'V',` in `project(...)` |
| `CHANGELOG.md` | new `## [V] - YYYY-MM-DD` section above the previous one (an existing `Unreleased` heading for V is renamed, not duplicated); update the link refs at the bottom: `[V]: https://github.com/caioquirino/spa-aec-dtln/compare/vPREV...vV` (for the first release: `.../releases/tag/vV`) |
| `packaging/debian/changelog` | new top stanza `spa-aec-dtln (V) unstable; urgency=medium`, bullets from the changelog, trailer ` -- Caio Quirino <3126925+caioquirino@users.noreply.github.com>  $(date -R)`; keep older stanzas. First release: edit the existing 0.1.0 stanza's date instead |
| `packaging/rpm/spa-aec-dtln.spec` | `Version: V`, `Release: 1%{?dist}`, new `%changelog` entry on top: `* $(date +'%a %b %d %Y') Caio Quirino <3126925+caioquirino@users.noreply.github.com> - V-1` |
| `packaging/aur/spa-aec-dtln/PKGBUILD` | `pkgver=V`, `pkgrel=1`; leave `sha256sums=('SKIP' 'SKIP')` (filled after the release exists) |
| `packaging/aur/spa-aec-dtln/.SRCINFO` | regenerate: `(cd packaging/aur/spa-aec-dtln && makepkg --printsrcinfo > .SRCINFO)` (only if `makepkg` exists; otherwise bump `pkgver`/`source` lines by hand and say so) |
| `packaging/aur/spa-aec-dtln-bin/PKGBUILD` | `pkgver=V`, `pkgrel=1`; `SKIP` checksum until published; regenerate `.SRCINFO` |
| `packaging/aur/spa-aec-dtln-git/PKGBUILD` | no change (`pkgver()` computes it); only touch `.SRCINFO` if the recipe changed |

If the release changes dependencies or install paths, also check `packaging/` recipes and README.

Date format reminders: the RPM and debian dates must be valid for their tools (`date -R` for
debian). An RPM `%changelog` with a wrong weekday produces a build warning.

## 5. Verify

```bash
# 1. every file agrees (mirrors the source job in .github/workflows/release.yml)
V=$(packaging/ci/version.sh)
head -1 packaging/debian/changelog | grep -F "spa-aec-dtln ($V)"
grep -E "^Version:[[:space:]]+$V\$" packaging/rpm/spa-aec-dtln.spec
grep -x "pkgver=$V" packaging/aur/spa-aec-dtln/PKGBUILD
grep -F "## [$V]" CHANGELOG.md
grep -E "^## \[$V\] - [0-9]{4}-[0-9]{2}-[0-9]{2}$" CHANGELOG.md   # dated, not Unreleased
# 2. the code still builds and the model-free tests pass (no logs printed)
meson setup build-release --wipe >/dev/null 2>&1 || meson setup build-release >/dev/null
meson test -C build-release 2>&1 | tail -n 8
rm -rf build-release
```

Run `git diff` and show the user a compact summary (files changed, the CHANGELOG section). Fix
anything that does not agree. Do not claim success without these outputs.

## 6. Commit (local) and ask before pushing

```bash
git add meson.build CHANGELOG.md packaging/
git commit -m "Release V"      # end with the Co-Authored-By line the harness requires
```

Releases are cut from `main`, and the tagged commit must be an ancestor of `origin/main`. Ask the
user how to land it: push `main` directly, or a `release-V` branch and PR (preferred if branch
protection requires it). Wait for the answer, then push over SSH. If a PR: wait for CI to be green
and for the user to merge; never merge it yourself.

## 7. Tag (separate confirmation)

Once the release commit is on `origin/main` and CI on it is green:

```bash
git fetch origin && git merge-base --is-ancestor HEAD origin/main && echo ok
```

Ask with AskUserQuestion, two questions in one call:

1. "Tag vV on <short sha> and push the tag? This starts the release pipeline." (yes / no)
2. "How should the GitHub Release end up?" — **Draft, review first (Recommended)**: stop at the
   draft and publish only when told; or **Publish right away**: publish automatically once the
   pipeline is green and the step 8 asset check passes.

The workflow always creates the Release as a DRAFT (`--draft` in `release.yml`, a deliberate safety
net); "publish right away" is done by this skill in step 8, never by changing the workflow. Only on
a yes to question 1:

```bash
git tag -a vV -m "vV" && git push origin vV
gh run watch --exit-status $(gh run list --workflow release --limit 1 --json databaseId -q '.[0].databaseId')
```

If a job fails, report which one and the cause (`gh run view <id> --log-failed`, skim, do not paste
secrets). Fix forward on `main`; deleting or moving a pushed tag needs the user's explicit
approval.

## 8. Review the draft, then publish

```bash
gh release view vV --json isDraft,assets,body -q '{draft:.isDraft,assets:[.assets[].name],body:.body}'
```

Check: draft is true; assets include the source tarball, `spa-aec-dtln-models-V.tar.gz`, `.deb` for
Ubuntu 26.04 / Debian 13 / Ubuntu 24.04, the `.rpm`, the Arch `.pkg.tar.zst`, and `SHA256SUMS`.
Offer to replace the generated notes with the CHANGELOG section (`gh release edit vV --notes-file
<file>`).

Then follow the choice made in step 7:
- **Draft**: report the checks and stop; publish (`gh release edit vV --draft=false`) only after the
  user says so.
- **Publish right away**: if every check passes, replace the notes with the CHANGELOG section and
  run `gh release edit vV --draft=false`. If any check fails, leave it a draft, report what is
  missing and ask. The yes at step 7 covers publishing only when the checks pass.

## 9. AUR (after the release is published)

Needs the user's AUR account and SSH key. Run the steps in `docs/RELEASING.md` (AUR): `updpkgsums`
and `makepkg --printsrcinfo > .SRCINFO` in `packaging/aur/spa-aec-dtln`, commit those checksums to
the repo (follow-up commit via the same push path as step 6), then copy `PKGBUILD` and `.SRCINFO`
into a clone of `ssh://aur@aur.archlinux.org/spa-aec-dtln.git`, commit and push only after the
user confirms. If the user has not registered the AUR packages yet, say so instead of trying.

## 10. Wrap-up

Report: version, tag, release URL, which assets exist, whether the AUR was updated, and open items
(weights-licence reply status per `docs/licence-question.md`, anything skipped). Keep it short.
