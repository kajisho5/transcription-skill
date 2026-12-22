# Changelog

## 0.16.3 - 2026-12-22

- fix: engine-wide language refusals name the model's languages (#80) (83c25cd)

## 0.16.2 - 2026-11-30

- Build(deps): Bump release-drafter/release-drafter from 7.10.0 to 7.11.0 (#71) (56950aa)
- Build(deps): Bump release-drafter/release-drafter/autolabeler (#70) (dd632e2)
- Build(deps): Bump softprops/action-gh-release from 3.0.3 to 3.0.4 (#60) (c102681)

## 0.16.1 - 2026-11-28

- fix(stable_ts): follow-ups to the script-alignment review (faster-whisper floor, 0.02 s boundary, lone surrogates, alignment validation) (#77) (6187c87)

## 0.16.0 - 2026-11-27

- feat: script alignment with stable-ts (engine stable_ts, ADR-052, roadmap step 8) (#76) (63331aa)

## 0.15.0 - 2026-11-26

- feat: one transcript per microphone (transcribe --per-channel, transcription/microphones) (#75) (9b64a71)
- docs(readme): parakeet needs silero-vad too; large-v3-turbo needs faster-whisper 1.1.0+ (#74) (4dbffe6)
- docs(readme): choosing an engine/model for English (opt-in, defaults unchanged) (#73) (d79b463)

## 0.14.0 - 2026-11-20

- Selections for editing by transcript: transcription/select turns word ranges and segments into removed spans with their gaps (ADR-050, Velisa ADR-032, roadmap step 18) (#72) (4bacd61)
- ci: Velisa's reusable changelog-check/release-guard; dependencies PRs release a patch (D36, D37) (#69) (7df1e90)
- ci(release): test the release commit before pushing it (#68) (0cbe863)
- ci: run contract-diff on every pull request (#66) (4be7156)
- ci: call Velisa's contract-diff on contract changes, one run per pull request (#65) (e22add0)
- fix(tests): remove the doctor tests' temporary workspaces (#64) (2bcc5d7)

## 0.13.1 - 2026-11-19

- ci: commit the contract as contract/contract.json (#63) (201c927)

## 0.13.0 - 2026-11-13

- Domain vocabulary from the programme, and timed post-corrections (ADR-047, roadmap step 11) (#62) (d377382)

## 0.12.1 - 2026-11-13

- Speaker merge runs diarization-skill's speaker-id conformance fixtures (ADR-046, roadmap step 17) (#61) (fb44271)

## 0.12.0 - 2026-11-13

- Phrase search: transcription find / search returns every timed hit (ADR-045, roadmap step 16) (#59) (625beab)
- docs(roadmap): add the ownership decisions of 2026-11-12 (#58) (dbed9a2)

## 0.11.4 - 2026-11-12

- faster_whisper: read the prepared WAV itself so PyAV 19 does not break recognition (ADR-044) (#57) (2113f2c)

## 0.11.3 - 2026-11-12

- Recordings in progress: transcribe --follow with finals that never change (ADR-043) (#56) (c781d2c)

## 0.11.2 - 2026-11-12

- Long recordings: chunked at pauses, parallel, cached per chunk, resumable (ADR-042) (#55) (8646c14)

## 0.11.1 - 2026-11-12

- fix(qwen3_asr): split space-separated words out of an untimed group (#54) (adb71b7)

## 0.11.0 - 2026-11-12

- Optional qwen3_asr engine: Qwen3-ASR-1.7B with forced-aligned word timestamps (ADR-041) (#53) (3580085)

## 0.10.0 - 2026-11-12

- parakeet-tdt-0.6b-v3 on speechcpp, distil-large-v3.5 on faster_whisper, per-model language limits (ADR-040) (#52) (079c8f9)

## 0.9.1 - 2026-11-12

- fix(words): robust dictionary version lookup and per-writer cache temp files (#51) (a5c452e)

## 0.9.0 - 2026-11-12

- feat(words): word index over the whole transcript; optional Japanese dictionary words (ADR-039) (#50) (6e1fb77)
- fix(release): Dependabot labels cannot raise the release level (#49) (836a147)
- Build(deps): Bump release-drafter/release-drafter from 6.4.0 to 7.10.0 (#48) (809a093)
- docs(roadmap): no live-streaming context (out of scope) (#47) (e4e6813)
- docs(roadmap): field review steps 9-12 (2026-11-05) (#46) (dc9e283)
- docs(roadmap): step 8 (script alignment with stable-ts) and review (#45) (4a3d0d0)

## 0.8.0 - 2026-10-31

- feat(engines): optional whisperX engine with wav2vec2 word alignment (ADR-038) (#44) (220a3f4)

## 0.7.10 - 2026-10-31

- STATE.md: note why #42 cut no release (#43) (29b38c0)
- Speaker merge input: fill speaker_id from diarization-skill turns (roadmap step 4) (#42) (0dad0ad)
- ci: no release for CI/docs/test-only merges; unit tests on every pull request (ADR-036) (#41) [skip release] (ce42fd2)

## 0.7.9 - 2026-10-31

- speech.cpp as an optional local engine speechcpp, run as its speech command (ADR-035) (#40) (ca6c46d)

## 0.7.8 - 2026-10-31

- Single-source the version: every reported version tested against pyproject.toml (ADR-034) (#39) (a52c8e4)

## 0.7.7 - 2026-10-31

- Haas-ja-v1.0 as an optional Japanese engine haas_ja with custom vocabulary (ADR-033) (#38) (bf75420)

## 0.7.6 - 2026-10-30

- ci: pin third-party actions by commit SHA (#37) (57c47f0)

## 0.7.5 - 2026-10-30

- Add `contract` alias of `skill --json` (roadmap step 2) (#36) (edcdaca)

## 0.7.4 - 2026-10-30

- fix: report the release version, single-sourced from pyproject.toml (#35) (3ae2255)

## 0.7.3 - 2026-10-30

- Add ECOSYSTEM_ROADMAP.md: gaps, wiring and PR-sized steps from the 2026-10-30 ecosystem audit (#34) (fc2cedd)

## 0.7.2 - 2026-10-22

- ci: bump GitHub Actions (checkout v7, setup-python v7, codeql v4 and others) (#33) (990eb5f)

## 0.7.1 - 2026-10-17

- docs(readme): fresnel-style header with a Liquid Glass app icon (#32) (0ca592f)

## 0.7.0 - 2026-09-13

- Add model management CLI (v1.1 roadmap item 3, last item) (04cba0c)

## 0.6.0 - 2026-09-13

- Add cache management CLI (v1.1 roadmap item 2) (55acced)
- Add vad_filter pass-through (v1.1 roadmap item 1) (c7f79d4)

## 0.5.0 - 2026-09-13

- Add vad_filter pass-through (v1.1 roadmap item 1) (#29) (867dbcb)

## 0.4.2 - 2026-09-13

- STATE.md: draft the v1.1 roadmap (#28) (dbdb36b)

## 0.4.1 - 2026-09-13

- STATE.md: bump recorded version to 0.4.0 after PR #26's release (#27) (7778701)

## 0.4.0 - 2026-09-13

- Add tsv and txt export formats (last v1 feature-roadmap item) (abbfe63)
- Fix default budget.timeout being shorter than budget.max_audio_seconds allows (45b9434)

## 0.3.2 - 2026-09-13

- Fix default budget.timeout being shorter than budget.max_audio_seconds allows (#25) (d499854)

## 0.3.1 - 2026-09-13

- STATE.md: update version/release history after PR #20, #22, #23 merges (#24) (0e691db)

## 0.3.0 - 2026-09-13

- Add batch mode: many transcribe requests, one process (v1 roadmap item 1/N) (3c5df87)

## 0.2.2 - 2026-09-13

- STATE.md: record the release-drafter dry-run bug and the stray draft release it left (#20) (e100276)

## 0.2.1 - 2026-09-12

- Fix release.yml: disable-releaser skips version resolution entirely, not just release creation (#23) (6318f1c)
- Fix release.yml: release-drafter@v6's output key is resolved_version, not resolved-version (#21) (d76af14)
- Fix release.yml: release-drafter@v6 has no dry-run input, use disable-releaser (#19) (f440766)
- STATE.md: record the v0.2.0 tag/release and how it actually happened (#18) (ec6e2b2)

## 0.2.0 - 2026-09-11

- Add GitHub automation: release automation, PR labeling, CodeQL, Dependabot, SECURITY.md (#12) (8c919fb)
- Multi-audio-track selection (--audio-stream) + fix stale STATE.md adapter claim (#11) (45235f2)
- STATE.md: record pending-human-approval items for OS-side execution (#9) (12c2c0b)
- Output-root policy: allowed_output_roots / --allowed-output for transcribe, segments, export (#8) (1d86508)
- Robust real-media tests via derived same-language fixture; clamp small segment end overruns (#7) (8ac7a61)
- OS contract alignment: skill_id, contract_version, dependencies, not_provided; SKILL_SPEC conformance tests; STATE.md (#6) (a5d1412)
- Add provides: publish Capability id transcribe.audio for cross-repository discovery (#5) (6578610)
- README: link subtitle-skill and describe its implemented scope (#4) (bac9a2c)
- README landing-page redesign with hero visual (#3) (e6cb8d4)
- Add GitHub Sponsors link (FUNDING.yml, README Support section) (20a6f9f)
- Input boundary: allowed roots, traversal/symlink refusal, workspace and cache separation (9695c14)
- Agent integration readiness: contract drift tests, run transport, provenance, audits (910bb6b)
- Engine ecosystem: EngineSpec, registry, constraint selector, offline mode (51a8d7f)
- Add transcription-skill 0.1.0: audio/video to validated Transcript (2c5220c)
- Initial commit (4f40f59)
