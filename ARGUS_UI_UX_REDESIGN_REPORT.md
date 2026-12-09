# ARGUS UI/UX redesign and frontend implementation

## Executive summary

ARGUS Reach now has a shared visual identity across its native launcher, Assist, Drive, Eye Lab, diagnostics, Companion, Watch and Care. Care puts urgent alerts and pending requests ahead of telemetry. The native launcher groups the nine launch targets into one keyboard-accessible module list and shows the selected module’s real process state and next action. The existing Python, Tk, OpenCV and local HTTP stack serves the entire interface.

Gaze remains communication-only. Drive still operates as a simulator with explicit local arming, immediate E-STOP and reset to disarmed. Camera and network validation used bounded synthetic or loopback fixtures. Physical motor output stayed **STOP**.

## What needed improvement

- The launcher presented nine equally emphasized cards, duplicated readiness information and scheduled additional polling callbacks after repeated actions. Camera conflicts became visible only at launch.
- Care mixed urgent requests, twelve telemetry cards, simulations and preferences in one long page. Several fields lacked programmatic labels. Failed actions could look successful, and recurring DOM replacement could drop keyboard focus.
- Native surfaces used multiple unrelated palettes. Some HUD strips collided with navigation or targets at small sizes. A fixed Drive preview and telemetry panel could hide parts of the arena, and Eye Lab could lose the lower telemetry rows.
- The full-frame HUD blending touched the entire image for small status bands. Companion built frames even in headless mode. Companion’s identity and simulated state also competed for the same header space.

## Design system

The original user-supplied JPEGs are stored without geometry or typography edits. Their sampled saturated colours were approximately `#6E29F6` to `#7129F9` for purple and `#C6F938` to `#C7FA39` for lime. The lockup anchors the launcher, Companion and Care header. The wordmark backs the sign-in page. Its original black backing is preserved, and the full lockup also supplies the Care favicon.

| Role | Final tokens |
| --- | --- |
| Foundation | Near black `#050505`, graphite `#121216`, surface `#1C1C23`, elevated `#25252E` |
| Boundary and controls | Divider `#383840`, interactive border `#767684` |
| Text | Primary `#F5F5F7`, secondary `#B4B4C0` |
| Selection and brand | Electric purple `#7129F9`, selected surface `#382557`, readable purple `#C6A7FF` |
| Primary action and focus | Lime `#C7FA39`, paired with near-black text |
| Operational status | Success `#86E2BB` on `#18362D`, warning `#FFD28A` on `#382B1A`, danger `#FFADB4` on `#42232C` |

`src/ui/brand.py` is the source for browser colour variables and native BGR values. The browser uses platform UI fonts at a 16 px base and system monospace for compact status data. Tk uses the toolkit font, with a larger and heavier workspace title. OpenCV uses the existing Hershey font and cached Devanagari/pictogram rendering for Assist.

The component rules use a 4 px spacing scale, 8 px control radii, 12 px panels and a 2 px visible focus outline. Browser buttons and links use at least 44 px targets. Hover transitions are 120 ms and disappear with `prefers-reduced-motion`. No critical command waits on an animation. A responsive breakpoint at 800 px stacks Care’s system column and a second at 440 px adapts forms to narrow screens.

Measured contrast on the selected pairs was 17.16:1 for primary text on graphite, 8.25:1 for secondary text on surface, 16.66:1 for near-black text on lime, 7.88:1 for danger text on its surface, 6.61:1 for purple text on selected and 3.79:1 for control outlines against the panel surface. These are sampled token-pair measurements.

## Screen-by-screen changes

| Screen | Implemented changes |
| --- | --- |
| Launcher | Module selector, task-specific details, camera detection and conflict messages, process start/stop, launch failure feedback, exit codes, readiness strip and compact layout. Enter activates the selected launch action. One periodic refresh reaps processes. The demo and Watch entries have simulation labels. |
| Assist | Dark theme uses shared surfaces, stronger selection borders, a slimmer dwell indicator and simpler task chrome. Gaze hitboxes and layout-specific calibration rules are preserved. Focus4, Horizontal2, Paginated9, manual input, confirm/cancel, Hindi labels and the light/high-contrast themes remain available. Rest Eyes shows a quiet, explicit paused screen and alternate resume keys. |
| Calibration | Steady calibration target, distinct settle/capture colour and progress, clearer prompt bands. Target coordinates, acceptance rules and recorded profiles are unchanged. |
| Drive | Simulator arena and command rail are separate. The rail shows accepted and proposed intent, gate, hand confidence and camera when present. The physical STOP status is persistent and the E-STOP latch has a dedicated high-contrast recovery banner. The native GUI and tests use the existing driver and local arming logic. |
| Eye Lab and diagnostics | Camera and gaze targets are labelled, the Eye Lab camera uses a proportional preview, and compact telemetry gives the gaze request gate priority. Diagnostics separates input, tracking, calibration, model and safety data and avoids placing live preview over the text. |
| Care | Navigation jumps to Requests, History and System. Pending and urgent queues lead. Quick replies, typed replies, acknowledgement, resolution, history filters/export, alert preferences and reminders remain available. Watch, read-only mobility, diagnostics and simulation controls use disclosures. LAN sign-in uses a labelled form with keyboard submission and visible errors. The interface distinguishes Care reconnection, Assist offline, stale telemetry and E-STOP in text. |
| Companion | Full logo, explicit connection and speech status, intentional expression hierarchy, fitted captions and reflowing simulated controls. Standalone and simulated sessions are identified. `--reduced-motion` fixes the face pose and headless execution skips render work. |
| Watch and Link | The local Watch display uses labelled source and cue, visible experimental/simulated context and explicit safety text. Link & Health remains an existing diagnostic command, accessible from the launcher. No new control surface or motor endpoint was introduced. |
| Raspberry Pi preview | Adopts the shared HUD, identifies synthetic or live camera input, and uses the correct keyword arguments for rendering the multimodal window. Native Pi performance remains unverified. |

## Engineering and accessibility

Care’s HTML, CSS and JavaScript live beside the Python server in `src/iot/web/`. The server routes the static assets locally. Login assets are available before authentication and the Care dashboard script and API stay behind the existing LAN session checks. Existing API routes, request/alert state transitions, auth cookies, local persistence and telemetry contracts were retained.

A single refresh path keeps the live polling cadence and reconnect backoff. Text updates only when values change and unchanged row markup stays mounted. Keyboard focus is recovered when a focused action changes with an update. Filters work against the latest available snapshot. The UI provides submitting, invalid, empty, offline and stale states. Care navigation uses semantic landmarks, a skip link, label-associated fields, page headings and live feedback for key changes. The browser loaded no off-device fonts, scripts or images.

OpenCV frame-only controls are accessed through the existing mouse, keyboard and gaze interactions. Their custom canvas does not provide the semantic structure of the browser surface. A full WCAG 2.2 AA conformance claim would require assistive-technology and representative operator testing.

## Files and dependencies

- **Created** `assets/brand/argus-lockup.jpg`, `assets/brand/argus-wordmark.jpg`, `src/ui/__init__.py`, `src/ui/brand.py`, `src/iot/web/care.html`, `src/iot/web/care.css`, `src/iot/web/care.js`, `src/iot/web/login.html`, `src/iot/web/login.js`, and `tests/test_argus_brand_ui.py`.
- **Modified application files** `scripts/run_argus.py`, `scripts/run_argus_launcher.py`, `scripts/run_companion.py`, `scripts/run_eye_diagnostic.py`, `scripts/run_hand_simulator_live.py`, `scripts/run_pi_deployment.py`, `scripts/run_simulator.py`, `src/camera/display.py`, `src/iot/dashboard.py`, `src/iot/patient_ui.py`, `src/reach/companion.py`, `src/reach/watch.py` and `src/runtime/unified_ui.py`.
- **Modified packaging and project records** `scripts/package_pi_deployment.py`, `scripts/stage_public_release.py`, `PROJECT_PROGRESS.md` and `SESSION_CHECKPOINT.md`.
- **Documentation and evidence** This report and the captures in `reports/argus_ui_screenshots/`.
- **Removed files or dependencies** None. Pillow for Tk artwork and OpenCV for native display were already available. No requirements files changed. Browser and screenshot executables were existing host verification tools.

## Performance

The shared native HUD replaces full-frame clone-and-blend passes with in-place opaque status bands. On the x86_64 host, a single-thread OpenCV microbenchmark measured the median of five batches of 250 draws, after 25 warm-up draws, with the same three-line header, one-line footer and status badge.

| Resolution | Previous | Redesigned |
| --- | ---: | ---: |
| 800 × 480 | 3.759 ms/draw | 0.328 ms/draw |
| 1200 × 900 | 12.522 ms/draw | 0.548 ms/draw |

This measures HUD composition only. Network timing, inference performance, full-app frame rates and physical Pi throughput are outside the measurement. Care also avoids unnecessary row replacement and keeps brand art local. No page-load latency or Pi RAM savings were measured.

## Validation

| Verification | Actual result |
| --- | --- |
| Python build check | `.venv/bin/python -m compileall -q src scripts tests main.py` passed. |
| Shell and JavaScript syntax | Each of `scripts/launch_argus.sh`, `scripts/launch_intel_demo.sh` and `scripts/install_raspberry_pi.sh` passed its own `bash -n`. `node --check` passed for both browser scripts. No project-configured frontend bundler or dedicated lint/type checker was available. |
| Dependency and whitespace checks | `.venv/bin/python -m pip check` reported no broken requirements. `git diff --check` passed. |
| Full automated suite | The pre-redesign suite contained 215 tests. The completed redesign suite with three targeted UI regressions ran **218 tests in 126.256 s**, with **218 passed, zero failures, zero errors and zero skipped**, in an isolated copy with the established virtual environment, local model fixtures and loopback enabled. |
| Browser workflow | Brave/Chromium headless exercised Care at 320, 390, 800 and 1280 px with no horizontal overflow. It verified logo loading, visible keyboard focus, skip navigation, reduced motion, a synthetic request, focus retention across polls, keyboard acknowledge, typed reply, resolution, filtering, reminders, simulated alert acknowledgement/resolution, disconnect/recovery and the keyboard-authentication error. Zero uncaught page exceptions and zero external page requests were observed. Existing Python tests cover valid LAN login, cookies and blocked motor access. |
| Native and packaging | Native launcher windows opened at 900 × 560 and 600 × 420. The fixture visited every module without starting a child application. Genuine model and camera inputs were unnecessary for the standalone render captures. See the smoke results below. |

The normal entry points returned exit 0 for the Tk launcher dry-run, camera-free Assist, keyboard-only Drive, standalone Companion with reduced motion, synthetic Pi multimodal window, synthetic Watch, Link health and the five-scenario platform demo. Direct `main.py` reported physical STOP. The Pi packager manifest included both the brand image and Care HTML/CSS/JS assets. The compact and desktop launcher windows were also opened with a mocked process manager.

The first bounded Assist GUI smoke inherited the desktop launcher’s authenticated LAN default briefly while using synthetic inputs and a temporary database. The verification was repeated with application networking explicitly disabled. The fixture pass had no physical motors or camera activation.

## Screenshots

All images are synthetic UI examples or captures of the mocked launcher. No live operator, real care record or credential appears in them.

| View | Before | After |
| --- | --- | --- |
| Launcher | [Desktop](reports/argus_ui_screenshots/before-launcher.png) | [Desktop](reports/argus_ui_screenshots/after-launcher.png) · [Compact](reports/argus_ui_screenshots/after-launcher-compact.png) |
| Care | [Desktop](reports/argus_ui_screenshots/before-care-desktop.png) · [Mobile](reports/argus_ui_screenshots/before-care-mobile.png) | [Desktop](reports/argus_ui_screenshots/after-care-desktop.png) · [Mobile](reports/argus_ui_screenshots/after-care-mobile.png) · [Sign-in](reports/argus_ui_screenshots/after-care-sign-in-mobile.png) · [Simulated alert](reports/argus_ui_screenshots/after-care-simulated-alert.png) |
| Assist | [Focus4](reports/argus_ui_screenshots/before-assist-focus4-800.png) | [Focus4](reports/argus_ui_screenshots/after-assist-focus4-800.png) · [Horizontal2](reports/argus_ui_screenshots/after-assist-horizontal2-800.png) · [Paginated9](reports/argus_ui_screenshots/after-assist-paginated9-800.png) |
| Calibration | [Embedded](reports/argus_ui_screenshots/before-calibration-800.png) | [Embedded](reports/argus_ui_screenshots/after-calibration-800.png) |
| Drive | [Idle simulator](reports/argus_ui_screenshots/before-drive-800.png) · [E-STOP](reports/argus_ui_screenshots/before-drive-estop-800.png) | [Idle simulator](reports/argus_ui_screenshots/after-drive-800.png) · [E-STOP](reports/argus_ui_screenshots/after-drive-estop-800.png) |
| Eye Lab and diagnostics | [Eye Lab](reports/argus_ui_screenshots/before-eye-lab-800.png) · [Diagnostics](reports/argus_ui_screenshots/before-diagnostics-800.png) | [Eye Lab](reports/argus_ui_screenshots/after-eye-lab-800.png) · [Diagnostics](reports/argus_ui_screenshots/after-diagnostics-800.png) |
| Companion and Watch | [Companion](reports/argus_ui_screenshots/before-companion-800.png) · [Watch](reports/argus_ui_screenshots/before-watch-800.png) | [Companion](reports/argus_ui_screenshots/after-companion-800.png) · [Watch](reports/argus_ui_screenshots/after-watch-800.png) |

## Launch and verify

Run these commands from the project root in the existing desktop environment. Launch one camera consumer at a time.

```bash
bash scripts/launch_argus.sh gui
bash scripts/launch_argus.sh care
# Open http://127.0.0.1:8765/ while Care is running.

# Camera-free preview, with the integrated dashboard disabled.
.venv/bin/python scripts/run_argus.py --no-camera --no-dashboard --gaze-backend geometric

# Standalone simulated expressions with a fixed pose.
bash scripts/launch_argus.sh companion --standalone --demo --reduced-motion

# Software-only safety walkthrough and regression checks.
bash scripts/launch_argus.sh demo
.venv/bin/python -m compileall -q src scripts tests main.py
.venv/bin/python -m unittest discover -s tests -v
```

The standard launcher routes also provide `assist`, `drive`, `eye-lab`, `watch`, and `health`. Existing camera and model prerequisites still apply to live Assist, Drive, and Eye Lab.

## Limitations and follow-up

- Pi 4 hardware, display drivers, actual touchscreen devices, assistive technologies and live gaze calibration by an operator were unavailable for this verification. A physical 4 GB ARM64 bench pass and representative accessible-use testing would extend the evidence.
- The prior repository audit’s Python 3.11–3.13 import error and Pi installer version-print defect are separate release blockers. This frontend change does not establish a fresh Pi deployment path.
- The local desktop Assist launch retains its existing LAN policy. Use the camera-free command above for private rehearsal. Changing networking defaults and validating publication or source license readiness remain separate decisions.
- No firmware, inference models, training data, calibration registries, patient records or network protocols were changed. Repository changes remain local.
