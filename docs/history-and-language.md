# Repository language and history

The repository owner requested English throughout the project and explicitly
authorized rewriting its public history. Maintained documents, UI labels,
comments, authored examples, tests, commit messages, pull-request descriptions
and release notes are English. The policy is recorded in [AGENTS.md](../AGENTS.md).
The CI language guard detects accidental East Asian script regressions; it does
not replace human review of English prose.

## Historical scope

The inventory contained 13 commits reachable from `main`, `feat/research-v0.2`,
`feat/research-v0.3`, `v0.2.0` and `v0.3.0`. Sixty-two distinct historical file
versions required translation. Each version retains its original capabilities,
limitations, source links and development sequence. Authors, committers, dates,
parent topology, file paths and modes were preserved. A verified complete Git
bundle backup preceded the rewrite.

Changed Git objects necessarily receive new hashes. Signatures on changed
objects cannot authenticate the new bytes and are removed; the unchanged
English initial commit retains its original identity. The
[machine-readable provenance](evidence/english-history-provenance.json) maps
old commits and blobs to their translated counterparts. A subsequent commit
records current verification and the English language policy at its actual time.

Publication is limited to the inventoried heads and tags. It uses an atomic
push with explicit expected-SHA leases, so concurrent ref changes stop the
operation. Release packages are rebuilt from the exact rewritten tags and
verified before their notes and assets are replaced. The temporary maintenance
branch is removed with its own expected-SHA lease.

GitHub can retain old commit URLs, cached views and read-only pull-request refs
after a history rewrite. Those provider-retained snapshots are outside ordinary
branch/tag history and cannot be rewritten by a force-push. This migration does
not claim their erasure. See GitHub's
[history-rewrite documentation](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository).

## Experimental provenance

The synthetic demo corpus was translated into distinct English examples. Its
character vocabulary now has 37 entries and the executable demo has 11,669
parameters. Its fitted values therefore change. The corresponding descriptive
parameter counts were corrected in the historical documentation.

Pretrained-model inputs, public checkpoints, benchmark questions, selected IDs,
scoring rules and thresholds were preserved. Historical evidence retains its
originally observed implementation hashes; the provenance mapping identifies
the corresponding English source. Historical measurements were not backdated
or given substituted execution hashes.

Both current public-model protocols were actually rerun after the runtime hash
changed. All scientific numerical outcomes matched the preceding runs. The
current aggregate JSON files are exact copies of the new summaries; elapsed
time, memory observations and execution identities reflect the new invocations.
The same frozen samples were reused, so these runs add no independent holdout
evidence. See the [ARC record](arc-reference-validation.md),
[external SAE record](external-sae-reference-validation.md), and
[software validation record](validation-v0.3.md).

One numerical test was adjusted separately from translation. Its fixed `1e-6`
tolerance was below one float32 step at the new synthetic score magnitude. The
independent formulas now agree within one actual score-dtype ULP, with relative
tolerance disabled, and the intervention must exceed 16 ULPs. Independent
formula checks, exact no-ops and restoration assertions remain in place.

## Working with an earlier clone

Use a fresh clone for the rewritten public history. Preserve any local work
before switching. Merging an old branch directly into the rewritten history can
restore the original objects and duplicate the development history; use the
commit mapping to move intentional local changes onto the new base instead.

The release download URLs are stable, but the rebuilt English packages have new
SHA-256 digests. Use the current `SHA256SUMS.txt` published with each release.
