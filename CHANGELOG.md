# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `alignment` matches threshold events from video regions and sensor columns.
- `idle` locates sustained holds and `coverage` compares labels with quotas.
- `view` links local camera playback with frame data. `rework` exports check
  findings and optional human review marks as JSON or Excel.
- `check` and `batch` accept `--episodes` for targeted review and `--cache-dir`
  for optional video measurement reuse across runs and threshold changes.
- `inspect` builds offline multi-camera contact sheets with recorded frame values.
- `relink` previews and verifies a detached final v3 video shard, then optionally
  writes a rechecked copy with an audit record.
- Batch checks with isolated workers and per-dataset deadlines.
- Matched-event CSV timing diagnostics with offsets and estimated clock drift.
- Optional video flicker warnings, structured video spans and local HTML review.
- Staged v3 recipe repairs and H.264 re-encoding with frame timestamp verification.
- Local `check --metadata-only` preflight and JSON scope with episode counts.
- Repeatable local benchmarks with `scripts/bench.py --dataset PATH`.
- `video_streams` checks that the container presents its first frame no later
  than the earliest episode `from_timestamp` (0 in v2), within `start_time_tol`:
  an mp4 edit list offset shifts every frame against the action and state data.
- `portability` accepts `allowed_extra`: derived top-level files or directories
  a training stack keeps inside the dataset (`layout.yaml`) no longer WARN on
  every run.

### Changed
- `nan_inf` WARNs instead of FAILing when every non-finite frame of a column is
  marked invalid by its `<column>_mask` (1 = valid) — a declared placeholder,
  not corruption. A NaN on a frame the mask calls valid still FAILs;
  `mask_suffix` renames or disables the convention.
- `video_black` accepts `tail_frames: 0` to keep the opening check only. On
  cold network storage the closing seek reads from the previous keyframe and
  can take longer than the rest of the run.
- `inspect` seeks across sparse sample gaps and reads small Parquet groups
  directly. `alignment` locates event windows on sorted timestamps.
- `batch` reuses workers and retains individual deadlines for timed checks.
- Sampled v3 checks filter Parquet rows before pandas conversion and seek
  to requested video intervals on regular timelines.
- Metadata commands and simple filter previews avoid reading frame tables.
- Statistics merge incrementally. Timestamp detection reads only two columns.
- Invalid profile thresholds and duplicate episode IDs fail before frame loading.
- The video edge check follows the final keyframe through the end of the file
  to catch black endings even across long keyframe intervals.
- Dataset comparison reports missing videos and added or removed video pointers.
- `tailor check` reports progress on stderr. `--io-timeout SECONDS` sets a
  deadline for the whole check, including input loading, and exits 124 on timeout.

### Fixed
- `video_files` reports transcoder backups of referenced shards
  (`file-000.pts_orig.mp4`) as WARN instead of rejecting the dataset; a backup
  whose original is itself unreferenced still FAILs.
- `video_sync` compares coverage durations across camera files whose time origins
  may differ. Use matched events to measure physical synchronization.
- Video file checks enumerate directories in batches and reuse lookups for
  shared shards, reducing file metadata queries on network storage.
- `nan_inf` detects non-finite values in declared custom numeric columns.
- `state_action_dims` checks the declared state dimension and allows datasets
  that omit the action feature.
- `--max-episodes` help clarifies that the limit applies to Parquet frame data.

## [0.14.1] — 2026-11-19

### Fixed
- LeRobot v3 acceptance rejects misplaced episodes, out-of-order Parquet
  rows across episodes or shards, and incorrect global episode windows.
  Window validation also runs in metadata-only checks.
- `tailor clean` recomputes existing numerical quantiles exactly across
  Parquet shards, so extreme outliers no longer distort percentile estimates.
  The dry run also reports drift in existing quantiles.

## [0.14.0] — 2026-11-19

### Added
- `tailor run RECIPE` previews a versioned YAML recipe. With `--apply`, it
  stages the filtered output, rechecks it, and publishes accepted datasets.
  JSON reports include both verdicts and the full plan, and the ledger records
  recipe, profile, and tool versions. See `examples/unitree.yaml`.

### Changed
- Hugging Face inputs use a commit-specific local cache so movable refs cannot
  blend files from different revisions. Remote recipes require an exact SHA.
- The reusable GitHub Actions workflow installs the matching Tailor release.

## [0.13.0] — 2026-11-19

### Added
- `tailor filter --dry-run` shows what will be kept and dropped before the
  optional LeRobot writer runs. Add `--json` for a versioned plan with
  full episode lists, per-episode reasons, and failures without an episode ID.

### Changed
- Combined rules preserve the first eligible duplicate after other removals
  are planned.

## [0.12.0] — 2026-11-11

### Added
- `index_column` check (closes #11): every row must satisfy
  `index == episode_offset + frame_index` (compared per row, order-free), and
  v3.0 rows must sit inside their declared `[dataset_from_index,
  dataset_to_index)` window. Catches rewrite/concat accidents that mislabel the
  global row identity — a real v3.0 dataset with 99.82% mislabeled rows passed
  the entire suite. Offsets accumulate *declared* lengths, so the verdict holds
  under `--max-episodes`. New corruptions: `index-mislabel` (old checks stay
  green on it — the blind spot reproduced) and `reordered-rows`.
- CI: `lerobot-compat` canary job. It re-resolves the newest upstream lerobot
  (`uv lock --upgrade-package lerobot`) and runs the fixture → check → filter
  pipeline end-to-end, so upstream import-path or dataset-format breaks fail
  CI instead of users (0.6.1 renamed `lerobot.types` in a patch release).
  Compatibility manually verified against lerobot 0.7.0 (released 2026-11-05):
  `delete_episodes`/`LeRobotDataset` signatures unchanged, dataset
  CODEBASE_VERSION still v3.0, `tailor[lerobot]` stays `lerobot[dataset]>=0.6`.
- `skill/`: usage cookbook in the report-interpretation skill — install,
  per-scenario commands, exit codes.

### Changed
- `frame_continuity` findings now come in three classes with different repairs
  (closes #11): `length_mismatch`, `reordering` (a complete permutation stored
  out of order — FAIL, not WARN: official readers use row position as frame
  identity), and `holes`. Previously any permutation reported as "dropped
  frames", sending the repair handoff toward the wrong fix.
- `stats_recompute` severity now tracks coverage (closes #11): below
  `coverage_threshold` (default 0.95) of `total_frames` sampled, drift
  downgrades to WARN naming the coverage fraction — a 20-of-426k sample cannot
  indict full-dataset stats.json. Full runs keep FAIL teeth.
- `video_content` frozen findings are now tagged by position: `frozen[prefix]`,
  `frozen[suffix]` (collection-side holds — post-reset init, post-success tail)
  vs `frozen[mid]` (content fault). New tunables `frozen_edge_s` (2.0) and
  `frozen_ignore` ([]) let profiles keep edge stalls counted in
  `frozen_by_position` but out of the verdict. Verdicts unchanged by default.

### Fixed
- `--json --markdown` together polluted stdout: the "markdown report: ..." line
  followed the JSON and every downstream `json.load` / `jq` in CI raised
  "Extra data". The notice now goes to stderr; stdout is parseable with a
  plain `json.load`. Reported by a user piping `--json` into CI.

## [Unreleased]

## [0.12.1] — 2026-11-12

### Fixed
- v3.0 chunked datasets whose episode `tasks` cell is a multi-element ndarray
  (e.g. DROID-style multi-task episodes) crashed the loader's truthiness test
  (`tasks or []` → numpy ValueError), which the defensive except swallowed —
  the whole dataset reported as unreadable with zero diagnostics (fixes #12).
  Legal shape now loads and checks clean. The except branch logs a per-file
  warning naming the unreadable parquet, so "unreadable" verdicts are traceable.
  New `--corrupt multi-task` fixture pins the regression.

## [0.11.0] — 2026-11-05

External-review round (issue-style triage by three criteria: unnoticed by the
author, hit by real data, cheap to fix). All six findings were verified
against the code first; one was partially false (schema_consistency already
covers all columns) and five shipped:

### Added
- v3 pointer self-consistency, both directions (`episode_files`, `video_files`):
  shards on disk that no episode references FAIL (data and video sides), and
  episode timestamp spans on one shard must not overlap. Gaps inside a shared
  shard WARN (episode deletion legally leaves them). Metadata-only, no decode.
  This closes the blind spot behind the README's unitreeh1 case: when the
  wrongly-pointed file happens to hold enough frames, existence checks and
  frame-count accounting both pass while real data sits unreferenced.
  Reproduce with the new `--corrupt orphan-shard` fixture.
- `--fail-on-skip`: exit 3 when any check was SKIPped. A remote meta-only run
  leaves file-dependent checks unjudged; a green exit there is not a full
  pass, and CI gates can now say so explicitly.

### Changed
- `--sample` default flips from `first` to `last`. The old default contradicted
  our own README ("tail-end episodes are a common corruption site that a
  first-N sample never sees"). Explicit `--sample first` keeps old behavior.
- `nan_inf` now scans every numeric `observation.*` / `action` column, not just
  `state`/`action` — extra scalar sensors and joint positions carry NaNs into
  training all the same. `zero_variance` / `stats_recompute` / `action_quality`
  remain state/action-scoped (documented in docs/checks.md).
- `stats_recompute` also recomputes `min`/`max` — they feed `action_quality`'s
  boundary test, and a corrupted range silently corrupted that verdict too.

### Fixed
- docs: `video_sync`'s v2.x SKIP now names its v2 substitutes
  (`video_streams` frame accounting, deep `video_content`).

## [0.10.1] — 2026-11-05

### Fixed
- `video_content`'s blur detection was rebuilt after a real-data validation
  round (lerobot/utaustin_mutex@v2.1: 1500 episodes, 1.4 GB, two cameras):
  - `--max-episodes` now limits the deep scan. It decoded every episode
    regardless of the sample (a 100-episode run still took 3m15s).
  - blur no longer compares Laplacian variance against a dataset baseline —
    variance cannot separate a defocused lens from a legitimately flat
    close-up (a wrist camera against a plain surface sits at 5-15, the same
    range as sensor noise). Detection now uses the p99 of |Laplacian| over
    the whole segment (normal cameras measure 76-128, a defocused lens 8-10,
    threshold 40) and requires ≥95% of frames edge-free: a working camera
    sees something sharp at some point, only a broken or dirty lens is
    edge-free throughout. The previous per-span check produced 404 false
    positives on one real wrist camera; the rebuilt check produces zero on
    the full 1500-episode dataset.
  - tunables: `blur_rel` (removed) is replaced by `blur_p99` (40.0) and
    `blur_cover` (0.95). Existing profiles that set `blur_rel` must switch.
- Fixture generator: new `video-blur` corruption (box-blurred frames,
  p99 8-10) so the rebuilt check has a positive case on both formats.

## [0.10.0] — 2026-11-05

### Added
- `tailor diff OLD NEW`: meta-level comparison of two dataset versions —
  structure, feature-schema drift, episode set/length changes, video pointer
  and file-size changes (a re-encode signal), stats drift. No decoding, no
  parquet parsing. Exit 0 identical / 1 differs, so a re-delivery is gated
  on "did anything change".
- `tailor datasheet PATH`: delivery document from one check-suite run —
  overview (scale, footage hours), feature table, acceptance verdicts,
  ledger lineage. `-o` writes a file; feed it to a dataset card or a
  handoff ticket.
- `video_content` check (OFF by default): full-decode content scan — frozen
  frames (near-identical run with ≥25% bit-exact repeats, distinguishing a
  stalled camera from a still scene), mid-file black spans, covered lens,
  over-exposure, persistent blur relative to the dataset's own Laplacian
  baseline with motion frames excluded. Opt in via
  `video_content: {enabled: true}` in a profile; absent = SKIP, so default
  runs stay at the seconds budget. v3 shards are decoded once and episodes
  judged on their metadata segments.
- `video_black` check: black openings/closings per video file (lens cap left
  on, camera that never started). Decodes only the first/last few frames —
  edge failures that frame counts and metadata cannot see. Tunables:
  `head_frames` (24), `tail_frames` (24), `dark_share` (0.9).
- `video_streams` gained four header-level sub-checks at zero decode cost:
  container fps vs the fps declared in `info.json` features (`fps_rel_tol`,
  default 5% — catches silent profile mismatches before they corrupt
  timestamp reconstruction), header duration vs frames/fps (`duration_tol`,
  default 2% — truncated recordings), rotation metadata (players rotate,
  loaders don't), and interlaced stream flags.
- Reference docs under `docs/`: `configuration.md` (every tunable with
  defaults, merge semantics, validation rules, starter recipes),
  `checks.md` (per-check logic, verdict capability, corruption repro),
  `cli.md` (every command, flag, exit code, JSON payload).
- `tests/test_docs.py` pins the docs to the code: tunable tables must equal
  DEFAULTS, every check must appear with its exact registry name, cited
  corruptions must exist, CLI flags must match `cli.py` in both directions.
- Fixture videos now carry deterministic grey-noise content (they were solid
  black before — fine when only counts were checked, wrong once content is),
  and the fixture `info.json` declares per-video `fps` like real datasets.

### Fixed
- The `episode_files` check was registered as `episode_files_exist`, so a
  profile could not address it (`unknown check` error) while every doc and
  test called it `episode_files`. Renamed the checker to match its output
  name; `tests/test_docs.py` now asserts registry keys equal reported names
  for all 25 checks.
- The fixture generator wrote BOTH the v2 and v3 video layouts into every
  dataset (orphan files nobody read until `diff` started scanning disk).

## [0.9.0] — 2026-11-01

### Fixed — found by validating against real v2.x datasets
- **v2.x video layout was wrong**: checks expected `videos/{key}/chunk-XXX/…`
  but the official v2.0/v2.1 template (verified on lerobot/pusht@v2.1) is
  `videos/chunk-XXX/{key}/…` — every v2.1 dataset misreported ALL video files
  missing. The synthetic fixture carried the same wrong layout, which is why
  tests stayed green; the fixture now matches the official template.
- HF downloads tripped the portability check: huggingface_hub's `.cache`
  bookkeeping dir is now in the allowlist.
- (with the repo@ref feature) local paths win before '@' splitting — a cache
  dir literally named `repo__name@v2.1` is a path, not a ref spec.

### Added
- `repo@ref` addressing: `tailor check lerobot/pusht@v2.1` checks a specific
  format-version ref (LeRobot datasets tag each version; main is always the
  latest). Ref-aware cache dirs — v2.1 and v3.0 of one repo never collide.
- Reusable CI workflow `.github/workflows/tailor-check.yml`: one `uses:` line
  gates a dataset in any repository's pipeline (verdict -> job result,
  markdown report -> run artifacts). README documents it as "Use as a CI gate".
- v2 filter support: closed after investigation — lerobot's edit engine only
  writes v3.0 (`CODEBASE_VERSION`), so filtering a v2 dataset silently
  upgrades the format; the convert-first guidance in the error message stays.
- `video_sync` check: cross-camera from/to timestamp drift per episode
  (v3.0 metadata level; v2.x SKIPs — no per-camera timestamps to compare).
  `tolerance` configurable, default 50ms; WARN with episode attribution.
- `tailor.stats.RunningStats`: numerically stable streaming stats
  (Chan et al. merge). stats_recompute and clean's recompute now fold
  per-episode/per-file instead of concatenating whole columns — peak
  memory O(one episode/file) instead of O(dataset), removing the OOM
  ceiling on million-frame recomputes.
- `clean --apply` on a dataset without meta/stats.json now CREATES it from
  recomputation (was: crash on backing up a nonexistent file). Dry-run
  reports the missing file honestly instead of "no drift".

## [0.8.1] — 2026-11-01

### Fixed
- README claimed video re-encode as part of the clean stage; it was never
  implemented. The Sew description now says so and points at the roadmap.
- `--max-episodes N --sample last` selects the LAST N episodes — a
  convenience sample of the head never sees tail-end episodes, a common
  corruption site.
- Determinism regression test: two fresh loads + runs must agree on every
  result field (pins the column cache and parallel video probing).
- Dead code removed (unreachable branch in `_longest_true_run`, redundant
  ledger wrapper in the CLI).

## [0.8.0] — 2026-11-01

### Added
- `enabled: false` in a profile switches a check off entirely: it is not
  executed, reports SKIP naming the profile, and contributes no episodes to
  `--from-check`. Orthogonal to severity remapping; non-boolean values are
  rejected loudly like every other profile key.

## [0.7.0] — 2026-11-01

### Changed
- **Performance**: each episode column is converted to a numpy array once
  and shared by every check (`DatasetSnapshot.col_array` / `trajectory_digest`);
  video probing reads container `nb_frames` metadata (header read instead of
  full demux) and runs in a thread pool; run-length scans (frozen actions,
  range-edge pegging) are vectorized; timestamps/frame-continuity checks are
  numpy-native; v2 episode parquets load in parallel. 150k-frame benchmark:
  checks stage 0.79s -> 0.22s, ~11x on pure check computation
  (`scripts/bench.py` reproduces; `make_fixture.py` gained --episodes/--frames).

### Engineering
- ruff rule groups extended (SIM/C4/RET/RUF), mypy `disallow_untyped_defs`,
  `py.typed` ships in the wheel; coverage floor 75 -> 82; tests run under
  pytest-xdist in CI (37s -> ~11s locally); pre-commit config added.
- release workflow is Trusted-Publishing ready (no PyPI token in CI).

## [0.6.0] — 2026-10-31

### Fixed
- **clean dry-run no longer writes to disk.** The timestamp-rebuild path used
  the write-through implementation, so a dry-run silently rewrote parquet
  files while reporting "nothing written". Dry-run now goes through a
  detect-only pass; two regression tests pin parquet bytes unchanged.
- **clean --apply now backs up the originals.** Timestamps were written
  before the backup ran, so `<dataset>_pre_clean/` archived the already
  rewritten data. Order is detect -> backup -> write; a regression test
  asserts backups are byte-equal to the pre-clean files.
- check exits 2 (not a traceback) when a HF download fails — the exit-code
  contract now covers network errors.
- filter re-checks the output under the SAME profile that drove the drops.
- empty-but-readable episode parquet no longer crashes state_action_dims.
- clean dry-run stats wording states the 0.1% noise floor and how it differs
  from the stats_recompute check tolerance, instead of "already consistent".

### Changed
- PyPI name is `lerobot-tailor` (the `tailor` name is taken); the CLI stays
  `tailor`. requires-python lowered to 3.11.
- action_quality now attributes episodes in check details, so
  `filter --from-check --drop-warn` can drop exactly the flagged episodes.
- dataset fingerprints include video file sizes (video carries most of the
  bytes; clean/filter outputs were previously indistinguishable).
- report footers and JSON summaries count skipped checks — a meta-only run
  reads "11 passed, 11 skipped" instead of a bare "11 passed".
- clean ledger events use one structured shape (`{"what": ...}`); torn tail
  lines in a ledger no longer break `tailor provenance`.
- duplicate detection shares one trajectory digest between the check and
  --dedupe; nan/inf detection vectorized; several duplicate helpers folded.

## [0.5.0] — 2026-10-31

### Added
- Provenance ledger (the Register stage): filter writes a birth record into
  the output dataset (source fingerprint, dropped episodes and reasons),
  clean --apply appends what it rewrote; one JSON line per event in
  meta/tailor_ledger.jsonl — the processing history travels with the data.
- `tailor provenance <ds>` renders the timeline. check stays read-only.
- Structural fingerprints (episode metadata + data file sizes) identify the
  dataset across operations.

## [0.4.0] — 2026-10-31

### Added
- `tailor clean`: deterministic repairs — meta/stats.json recomputed from
  parquet (video entries preserved), timestamps rebuilt as frame_index/fps.
  Dry-run by default; --apply writes with per-file backups to
  <dataset>_pre_clean/ outside the root, then re-checks automatically.
  Same-process re-checks see fresh data (v2 frame cache invalidated on rewrite).
  73 tests; coverage floor holding (75% gate, 79% actual).

## [0.3.0] — 2026-10-31

### Added
- Remote acceptance: `tailor check org/name` pulls only `meta/*` from the
  Hugging Face Hub (respects `HF_ENDPOINT`) and runs all metadata-level checks;
  `--full` snapshots the whole repo for the complete run. File-presence checks
  SKIP honestly in meta-only mode instead of faking a FAIL.
- Zip support: `tailor check dataset.zip` extracts and peels wrapper
  directories automatically.
- huggingface-hub as a runtime dependency (light: requests/tqdm only).
- Engineering hardening: mypy (clean) in dev + CI, py.typed + public API
  exports, pytest-cov with a 75% floor (baseline 79%), CI matrix
  ubuntu/macos × py3.12/3.13, CHANGELOG / CONTRIBUTING / PR template /
  dependabot (actions), release workflow now also cuts a GitHub Release from
  the changelog.

## [0.2.0]

### Added
- `clean` commands (timestamp rebuild, stats recompute) on official `compute_stats`
- provenance ledger + registration

## [0.2.0] — 2026-10-27

### Added
- `filter` command (the Cut stage): explicit / rule-based (`--min-length`,
  `--dedupe`) / check-driven (`--from-check`, `--drop-warn`) episode removal on
  lerobot's official `delete_episodes` engine behind the `[lerobot]` extra;
  output is re-checked automatically, every drop printed with its reason.
- Nine new acceptance checks: `video_files`, `video_streams` (PyAV:
  decodability, frame counts vs episode lengths, resolution),
  `zero_variance`, `schema_consistency`, `frame_continuity`,
  `training_readiness` (profile-driven chunk_size), `portability`,
  `duplicate_episodes`, `splits` — 22 checks total.
- `--markdown report.md` (PR/dataset-card friendly output) and
  `--fail-on-warn` (strict CI gate).
- Configurable acceptance profiles (`--profile`): per-check thresholds and
  WARN/FAIL severity remapping in versioned YAML — the dataset SLA lives in git.
- `stats_recompute` (declared stats vs recomputed means) and `action_quality`
  (frozen runs, range-edge pegging, jump detection) checks.
- Real-dataset validation on `lerobot/unitreeh1_fold_clothes` (921 MB): tailor
  caught a genuine shard-pointer defect (episode 37 unreadable by the official
  reader) and a gripper pegged at its range edge for 29 frames; reported
  upstream with a reproducer.

### Changed
- `requires-python` >= 3.12 (aligned with lerobot).
- LeRobot v3.0 support in loader (shard pointers, per-episode metadata),
  format normalization keeps the expectation layer version-free.

## [0.1.0] — 2026-10-26

### Added
- Initial acceptance suite: 11 checks over LeRobot v2.0/v2.1 datasets,
  dual-format fixtures with 6 injected corruptions, `tailor check` CLI with
  `--json` / `--max-episodes` and 0/1/2 exit-code contract.
- CI (ruff + pytest), Trusted Publishing release workflow, bilingual README
  (English / 简体中文).
