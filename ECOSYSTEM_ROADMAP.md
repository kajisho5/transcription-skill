# Roadmap — transcription-skill

Part of the [AI Video Production OS](https://github.com/kajisho5/AI-video-production-OS/blob/main/docs/ecosystem/ROADMAP.md) ecosystem: department **認識 (Recognition)**, status `active`.
Written from a read-only audit of this repository on 2026-10-30. Each step below is meant to be one pull request; tick it off by linking the PR.

## Where it stands

0.12.1, version single-sourced from `pyproject.toml` (step 1). faster-whisper engine (plus optional haas_ja, speechcpp, whisperx and qwen3_asr), offline mode, cache, export json/srt/vtt/tsv/txt, batch, word index over the whole transcript and optional Japanese dictionary words (step 13), English and European model options with per-model language limits (step 14), Qwen3-ASR with forced-aligned word timestamps (step 15), phrase search `find` / `search` (step 16). Unit CI runs on every pull request (#41); heavy jobs are manual.

## What this repository owns

`ecosystem.json` gives each job to exactly one repository. Work outside this list belongs to its owner and is handed over, not re-implemented.

| Owned job | Status | Note |
|---|---|---|
| 文字起こし | done | one engine; one language per transcript; speaker_id null from recognition, filled from diarization-skill turns by a speaker merge (step 4), a copy of diarization-skill's assignment rule, passing its conformance fixtures (step 17) |
| 文字起こしの語句検索 | done | `transcription find` / `search` (step 16, ADR-045; [Velisa ownership decisions 2026-11-12](https://github.com/kajisho5/Velisa/blob/main/docs/ecosystem/DECISION_LOG.md)) |

## Wiring

Agent wires transcribe (ADR-024), with diarization-skill's turns as `speaker_turns` when speaker ids are asked for (video-production-agent#111, its ADR-096); segments/export/check/batch unused. Extracts audio with ffmpeg directly (by design).

## Steps

- [x] **1. Single-source the version** — coordinated with the agent's version gate; read from `pyproject.toml` (#35), every reported version tested against it, ADR-034 — [#39](https://github.com/kajisho5/transcription-skill/pull/39)
  - Done when: `skill --json` version == tag
- [x] **2. `contract` alias of `skill --json`** — same command name as the other skills — [#36](https://github.com/kajisho5/transcription-skill/pull/36)
  - Done when: outputs match
- [x] **3. Run CI on PRs** — owner decision on Actions minutes: every PR (and push to `main`) runs the `unit` matrix only; the heavy `integration`/`engines` jobs stay manual in `heavy-tests.yml`. Made safe first: CI-, docs-, test-only merges no longer cut a release, so they never drift video-production-agent's version pin (ADR-036) — [#41](https://github.com/kajisho5/transcription-skill/pull/41)
  - Done when: a green run recorded
- [x] **4. Speaker merge input** — accept diarization turns, fill speaker_id — `transcription/speakers` (CLI `speakers --turns`) and `speaker_turns` on transcribe read diarization-skill's `diarization-skill/turns@1` and apply its ASSIGN rule; never cached, ADR-037 — [#42](https://github.com/kajisho5/transcription-skill/pull/42)
  - Done when: schema test with non-null speaker_id
- [x] **5. Optional second engine** — Japanese-tuned model: Haas-ja-v1.0 as `haas_ja` (Linux + NVIDIA GPU), custom vocabulary, ADR-033; GPU run still to do — [#38](https://github.com/kajisho5/transcription-skill/pull/38)
  - Done when: selector tests
- [x] **6. Optional engine without Python or CUDA** — speech.cpp's `speech` command as `speechcpp` (ReazonSpeech v2, parakeet-ja, Haas-ja, Qwen3-ASR on Metal/Vulkan/CPU), commercially licensed models only, never downloads, ADR-035 — [#40](https://github.com/kajisho5/transcription-skill/pull/40)
  - Done when: fake-binary unit tests and the real binary on the Japanese fixture in the `engines` CI job
- [x] **7. Optional word-alignment engine for English** — whisperX as `whisperx` (wav2vec2 forced alignment, en/ja, alignment weights Apache-2.0 checked on the model cards), no diarization (diarization-skill keeps 話者識別), ADR-038 — [#44](https://github.com/kajisho5/transcription-skill/pull/44)
  - Done when: fake-module unit tests in the unit matrix; a real run still to do
- [x] **8. Script alignment (forced alignment)** — a known script (台本, or the speaker's own text) aligned to the audio instead of recognised: word and segment timestamps for the given words, in the same transcript schema with `source: aligned` and every word the aligner could not place marked, never invented. stable-ts (MIT; it runs Whisper weights, MIT) as an optional engine `stable_ts`, offline after the model is present. Consumers: subtitle-skill cues from a script, dubbing-skill source timing (its step 11), audio-production FILLER_REMOVE when the script is the reference
  - Done when: ADR (engine, weights, Japanese); on a fixture read from a known script, ja and en, the median word-start error is under 0.1 s; a script line that is not spoken is reported as unaligned
  - Done: engine `stable_ts` (stable-ts 2.19.1 MIT on the faster-whisper Whisper checkpoints MIT, optional `[stable-ts]` extra), request `script_text` / CLI `--script`, transcript `alignment` (`source: aligned`, unplaced lines and words listed, never timed) and `segments[].script_line`, Japanese per Whisper token, ADR-052. Synthetic fixtures with known starts, CPU `tiny`: median start error en 0.070 s, ja 0.047 s, the unspoken line reported in both (`base`/`small` fail the bound on English: 0.198 / 0.211 s). Natural speech and real recordings not measured — [#76](https://github.com/kajisho5/transcription-skill/pull/76)
- [x] **9. Recordings in progress (growing files)** — `transcribe --follow` reads a recording still being written in windows and emits partial and final segments with stable ids as JSON lines; finals never change after they are emitted. Field review 2026-11-05 (Velisa ROADMAP, third round)
  - なぜ要るか：終日の収録でも、収録中から文字起こしを進められる
  - Done when: a fixture appended in 5 s windows yields finals equal to a batch run within a stated WER
  - Done: `transcribe --follow` (JSON lines, finals never change, ADR-043); tone fixture exact, faster-whisper `tiny` on a 47 s file written in 5 s windows WER 0.010-0.021 against one pass (bound 0.1) — [#56](https://github.com/kajisho5/transcription-skill/pull/56)
- [x] **10. Long recordings: chunked, parallel, resumable** — 2-8 h inputs split at pauses (media-analysis-skill speech regions when present), chunks transcribed in parallel up to a stated limit, cached per chunk, resumed after a stop; the GPU and the realtime factor are in the result — `chunk_seconds` / `parallel` (1-8) / `speech_regions` (level fallback), per-chunk cache under `chunks/`, `provenance.chunking` with device and realtime factor, ADR-042; checked on a 188 s concatenated fixture with faster-whisper `tiny` (not 1 h), exact join tests on a tone fixture — [#55](https://github.com/kajisho5/transcription-skill/pull/55)
  - なぜ要るか：終日の学会収録を、時間内に、落ちても途中から文字起こしできる
  - Done when: a 1 h fixture split into chunks gives the same words as one pass at the joins (no lost or doubled words), and resumes after a kill
  - Done: checked on 188 s instead of 1 h, because the join logic does not depend on the length (ADR-042): `en_short.wav` 24 times, 30 s chunks, faster-whisper `tiny` gives the one-pass words at all five joins, and a CLI run killed after two chunks resumes to the same segments (`LongRecordingTests`). A 1 h or longer recording has not been run
- [x] **11. Domain vocabulary from the programme** — a vocabulary built from the programme, the abstracts and the slide text (slide-sync-skill import) passed to the engines that take hotwords or a prompt, and a post-correction list (wrong form → right form) applied with each replacement recorded — `domain_vocabulary` (programme / slide-sync `deck.json` / speakers / terms; fixed term rule, Japanese opt-in) to `initial_prompt` or haas_ja `vocabulary`, `corrections` with each replacement in `provenance.corrections.applied` with its time, ADR-047 — [#62](https://github.com/kajisho5/transcription-skill/pull/62)
  - なぜ要るか：医学用語・薬剤名・演者名の誤認識を、手直しする前に減らせる
  - Done when: a fixture with five drug names improves their recognition, and every replacement is listed with its time
  - Done: `en_drugs.wav` (five drug names, espeak-ng) with faster-whisper `tiny`: 0/5 names without, 4/5 with the programme's terms, 5/5 after two corrections, both listed with word times (`DomainVocabularyTests`); other models and Japanese recognition not measured
- [x] **12. One transcript per microphone** — ([#75](https://github.com/kajisho5/transcription-skill/pull/75): tool `transcription/microphones`, CLI `transcribe --per-channel`, ADR-051) `transcribe --per-channel`: each mic track transcribed on its own and merged by time, with `speaker_id` taken from the mic when the tracks are clean (diarization-skill is not needed then), and cross-talk words dropped by level
  - なぜ要るか：ピンマイクを個別に録った対談やパネルで、話者の取り違えが起きない
  - Done when: a 2-mic fixture with bleed gives each word once, under the right speaker
  - Done: two microphones with -10.5 dB bleed (`tests/test_microphones.py`): every word once under the right speaker, the 7 bleed words dropped by level, the two words said at the same time both kept (one in `overlapping_segments`, since segments never overlap). Separate files per microphone; a polyphonic file is split per channel first
- [x] **13. Word numbers and Japanese dictionary words** — every word gets `index` (0-based over the whole transcript) as the word-number base of editing plans; `word_segmentation: "dictionary"` (ja, optional `[ja]` extra) re-splits segments into dictionary words with engine timings mapped on (`timing: measured | interpolated`) and a coarse `pos` that qc-skill reads (`particle`, `auxiliary`), ADR-039
  - Done when: mapping, POS, fallback, refusal and cache-key unit tests, the real tokenizer in the unit matrix; a run on real Japanese recognition output
  - Done: run once by hand on `ja_short.wav` with faster-whisper `base`: 26 dictionary words, no fallback (ADR-039). The fallback rate on longer real recordings is not measured
- [x] **14. English and European model options** — `parakeet-tdt-0.6b-v3` on `speechcpp` (25 European languages, word timestamps, CC-BY-4.0 with its attribution recorded) and `distil-large-v3.5` on `faster_whisper` (English only, MIT); a model limited to some languages refuses another language, or none, before audio work; defaults unchanged, ADR-040 — [#52](https://github.com/kajisho5/transcription-skill/pull/52)
  - Done when: fake-binary and fake-module unit tests in the unit matrix; the European model on the English fixture in the manual `engines` job still to run
- [x] **15. Word timings for Qwen3-ASR** — `qwen3_asr`: Qwen3-ASR-1.7B recognition plus Qwen3-ForcedAligner-0.6B word timestamps (both Apache-2.0, pinned revisions) through qwen-asr (optional `[qwen3-asr]` extra, Python 3.10+, CUDA GPU or CPU); 11 languages; every word time an aligner prediction, repaired values never used; never downloads while transcribing; defaults unchanged, ADR-041 — [#53](https://github.com/kajisho5/transcription-skill/pull/53)
  - Done when: fake-module unit tests in the unit matrix; the real models on the Japanese and English fixtures in the manual `qwen3_asr` job still to run
- [x] **16. `find` / `search`: phrase → timed hits** — this repository keeps 文字起こしの語句検索 and implements it ([Velisa ownership decisions 2026-11-12](https://github.com/kajisho5/Velisa/blob/main/docs/ecosystem/DECISION_LOG.md)). `transcription find <transcript.json> <phrase>` returns every hit with its start and end, segment id, word indices and `speaker_id`; Japanese is matched after the same normalisation as the word index (width, long vowel marks); standard library only, offline, deterministic; a tool in `contract --json` so the agent can wire it (video-production-agent step 33) — `transcription/find` (CLI `find`, alias `search`; ADR-045, 0.12.0): exact, then normalized (NFKC, casefold, long vowel marks, whitespace / punctuation ignored, across word and segment boundaries), then optional approximate hits with their ratio; `tests/test_search.py` — [#59](https://github.com/kajisho5/transcription-skill/pull/59)
  - Done when: a fixture with a phrase spoken three times gives three hits with word times, a phrase across a segment boundary is found, a phrase not spoken gives zero hits (not an error), and `contract --json` lists the tool
- [x] **17. Speaker merge shares diarization-skill's conformance fixtures** — diarization-skill owns the speaker-id assignment rule; the merge here (step 4, ADR-037) is a copy of the same rule ([Velisa ownership decisions 2026-11-12](https://github.com/kajisho5/Velisa/blob/main/docs/ecosystem/DECISION_LOG.md)). Run diarization-skill's published conformance fixtures (transcript + turns → expected `speaker_id` per word and segment) in this repository's tests, pinned to a fixture version, and say in the contract that the merge follows that rule — vendored `fixture_version` 1 in `tests/fixtures/speaker_id_conformance/`, pinned by SHA-256 and compared with diarization-skill main in the unit CI (`tests/test_speaker_conformance.py`); the `transcription/speakers` tool states the rule under `rule` (ADR-046, 0.12.1) — [#61](https://github.com/kajisho5/transcription-skill/pull/61)
  - Needs: diarization-skill step 9 (the fixtures)
  - Done when: this repository's CI passes the shared fixtures, and a fixture change in diarization-skill fails here until it is taken
- [x] **18. Selections for editing by transcript** — under [Velisa ADR-032](https://github.com/kajisho5/Velisa/blob/main/docs/adr/ADR-032-editing-by-transcript.md) (D47) this repository says where selected words are: `transcription/select` (CLI `select`) turns word index ranges and segment ids, to remove or to keep, into removed spans with the window each cut edge may use (the gap to the kept speech, by time), the sentences, speakers and seconds touched; overlapping kept speech is refused unless `overlap: include`; rule `transcript-selection@1`, conformance cases in `tests/fixtures/selection_conformance/`; additive (ADR-050)
  - なぜ要るか：文字起こしの文や単語を選んで消す・残す編集で、どこからどこまでが消えるかを時刻で渡せる
  - Done when: the conformance cases pass (one word, a sentence, keep with lead-in and tail, two speakers, crosstalk refused and included, Japanese, a segment without words, refusals) and `contract --json` lists the tool

## Boundaries

stepcap has its own faster-whisper voice notes.

---
Engine for every media operation: [ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill) (3.x, 42 tools, contract_version 2.0; treated as complete, proposals go to Velisa's ROADMAP). Orchestrator: [video-production-agent](https://github.com/kajisho5/video-production-agent).
