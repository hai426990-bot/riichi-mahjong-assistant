# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-12-30

### Changed
- **Strategy Quality Upgrade (`src/engine/riichi_shanten.py`)**:
  - Added `_calc_open_yaku_viability()` and Tanyao-only ukeire filtering (including `tanyao_only` 2-step lookahead) so open hands no longer chase fake no-yaku draws (`L401`, `L405`–`L417`, `L145`) or sacrifice shapes to keep yaku-destroying terminal/honor doras (`切无役宝牌`).
  - Strengthened open-hand live Yakuhai pair retention (`-45.0`) and prevented throwing away doras in `_best_post_call_cut()` for marginal wait gains (`L260`).
  - Added menzen-preservation rules for Tanyao-only calls at `open_melds == 0`: skip `2+` shanten calls, require `>= 2` post-call doras + `>= 12` Tanyao draws (without cutting dora) for `2→1` shanten calls (`L399`, `L286`), and skip ultra-weak 0-dora `1→0` traps when closed 1-shanten is wide.
  - Added unique-pair protection (`拆唯一雀头`, `L242`), stronger closed-hand Tanyao + dora synergy (`L276`), isolated tile preference tuning, tenpai wait-shape/expected-han scoring (`L383`), and explicit `建议立直` / `可默听/立直` tags on clean closed tenpai hands.
  - Added 10 regression tests across `tests/test_calls.py` and `tests/test_yaku_learning.py` covering every real-game failure case from tonight's session log.

## [1.0.0] - 2026-12-30

### Fixed
- **Open-Hand & Call No-Yaku Hardening (`src/engine/riichi_shanten.py`)**:
  - Added `_are_self_melds_incomplete()`, `_evaluate_open_tenpai_yaku()`, and unified `_should_recommend_call()` across all four pon/chi decision branches (located and unlocated candidates), always passing existing open melds and refusing to treat `dora_count >= 2` or unconfirmed potential yaku as valid yaku.
  - Prevented open-hand calls from destroying existing Tanyao / Honitsu (even when existing open-meld tiles are partially unrecognized), blocked dead katagari waits where every yaku wait has 0 live tiles, and disabled `对对和倾向` once an open chi exists.
  - Added rescue logic so dead 0-yaku open tenpai hands accept Yakuhai/yaku calls that restore a real yaku path.
  - Upgraded `_best_post_call_cut()` to rank post-call discards by yaku preservation, katagari status, and live yaku wait counts while keeping returned `(shanten, ukeire, cut)` values accurate.
  - Added a yaku verification guard to `RiichiHeqieEngine.evaluate()` before returning `TSUMO` on open hands at `shanten == -1`, strengthened dead 0-yaku open-tenpai penalties (`-1200.0` confirmed, `-1100.0` when standing Tanyao can still be salvaged on incomplete melds), and fixed `is_tanyao` to exclude terminal/honor open melds and incomplete open melds.
  - Added regression tests in `tests/test_calls.py` and `tests/test_yaku_learning.py` covering real-session no-yaku traps, rescue calls, katagari dead waits, and false open-hand `TSUMO` prevention.

### Changed
- Prepared public open-source release `v1.0.0` and updated repository status banner in `README.md`.

## [1.0.0-rc.1] - 2026-12-27 (Private Acceptance)

### Added
- **Zero-OpenCV Core Pipeline**: Pure Python + NumPy + Pillow + `mss` capture, slot segmentation, multi-channel template matching, glare-masked dora detection, and global `<= 4` copy conflict resolution.
- **Click-Through Browser Overlay**: Win32 `WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE` + `WDA_EXCLUDEFROMCAPTURE` overlay anchored to Edge/browser Mahjong Soul client area.
- **Single-Page Learning Workbench (`src/dashboard.html`)**:
  - Accurate wait analysis including 0-remaining dead waits, source breakdowns, multi-wait shape labels, and katagari (片和) no-yaku warnings.
  - 34-tile remaining matrix with river + 4-seat open-meld subtraction and manual quick adjustments.
  - Real-time yaku direction roadmap honoring locked open melds.
  - Interactive AI-vs-user discard comparison with explanations and persistent study notes (`data/study_notes.json`).
  - Interactive Han/Fu/Points simulator, yaku reference guide, common-mistakes checklist, and history replay/practice tab.
- **4-Seat River & Open-Meld Scanner (`src/table_scanner.py`)**:
  - Orange bevel separation for tightly stacked multi-row rivers.
  - Automatic 1-point perspective un-skew (`x_vp = 0.50`) and 92nd-percentile bevel trimming for self open melds (`m:self`).
  - Left-to-right self-meld ordering preservation after global `<= 4` consistency clipping.
- **Call Prompt Detector (`src/call_detector.py`)**:
  - Real `chi.png` / `pon.png` / `skip.png` template matching with chroma-penalized NCC and horizontal NMS.
  - Multi-candidate call fallback evaluation when the glowing discarded tile is not uniquely locked.
- **Open-Source Readiness**: Added MIT `LICENSE`, `NOTICE`, `.gitattributes`, `.editorconfig`, `pyproject.toml`, `requirements-dev.txt`, `packaging/riichi_assistant.spec`, `docs/BUILDING.md`, `CONTRIBUTING.md`, `SECURITY.md`, GitHub Actions CI, and issue/PR templates.

### Fixed
- Prevented flat-background divide-by-near-zero inflation in `_ncc_2d_fast`.
- Lowered ink aspect-ratio lower bound from `0.22` to `0.15` so narrow `2s` tiles are no longer dropped in rivers/melds.
- Prevented `断幺九` from being falsely recommended as ready/near after open melds containing terminals/honors or when open melds are not yet fully recognized.
- Clamped face reference luminance in self-meld bevel trimming so specular glare does not crop half of `发` (`6z`).
- Expanded default window-exclusion rules to avoid hijacking console/IDE windows (`雀魂辅助助手`, PowerShell, Terminal, etc.) and prioritized browser windows over non-browser matches.
- **Memory Stability & Performance Hardening**:
  - Optimized `calc_shanten_standard` (precompute suit blocks once, O(1) honor head update) and `_calc_expected_tenpai_waits` (skip full `calc_ukeire` on non-tenpai branches + per-call memo), cutting 14-tile tenpai evaluation latency from **`346 ms` to `57.8 ms` (`6.0×` faster)** and full test suite runtime from `84.4s` to `26.0s`.
  - Replaced full-file `read_text()` in `SessionRecorder.list_recent_logs()` with bounded tail reading (`<= 512 KiB`, O(1) memory).
  - Added idle redraw signature caching in `src/browser_overlay.py` to skip redundant `canvas.delete("all")` and redraws when state/geometry are unchanged.
  - Added `ScreenCapturer.close()` / context manager support in `src/capture.py` for clean `mss` handle release.
  - Added `Content-Length` (16 MB max) and JSON error guards in `web_monitor.py` `Handler.do_POST`.
  - Added `tests/test_stability_perf.py` covering bounded caches, `tracemalloc` steady-state growth, >1.5 MB log tail reads, payload caps, and engine latency.
- **Worktree Workflow & Acceptance Gates**:
  - Added `docs/WORKTREE_WORKFLOW.md`, `tools/worktree.ps1`, and `docs/ACCEPTANCE_CHECKLIST.md` to support private-first validation, isolated parallel feature worktrees, and Private → Public transition.
- Added automated unit tests (54 total) covering shanten/ukeire, recognition, calls, river/meld scanning, perspective deskew, yaku/scoring, learning APIs, and stability/perf.
