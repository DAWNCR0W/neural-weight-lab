# Repository instructions

## Language

Keep the English source README, localized editions, and application translations
in sync. Use `en`, `ko`, `ja`, `zh-CN` and `es` for the workbench. See
[the translation guide](CONTRIBUTING.md#translate-the-workbench) for the catalog
format and tests. Maintain other documentation, comments, test descriptions,
commit messages, pull requests and release notes in English.

Do not silently translate an external benchmark input or relabel a measured
output: that changes the experiment. Preserve pinned sources and document their
identity and experimental meaning in English.

## Research integrity

Separate software correctness, local interventions and measured model ability.
Keep neutral and negative outcomes, frozen evaluation choices, source hashes,
restoration checks and uncertainty visible. Never describe finite sample gates
as a guarantee for every input or every capability.

Run the relevant software checks before publication. When implementation files
covered by a reference record change, preserve the previous record's provenance
and run the reference protocol again before claiming current-code verification.
