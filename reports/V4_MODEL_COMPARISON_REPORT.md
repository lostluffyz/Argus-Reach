# GazeNet V1 versus V4 on the development host

V1 remains the default. The imported reports give a lower independent-test mean angular error for V1. The laptop benchmark found a similar V4 ONNX prepared-tensor mean and a higher V4 ONNX p95. This does not establish a V4 accuracy or performance advantage.

| Imported research metric | V1 DS-CNN | V4 |
| --- | ---: | ---: |
| Parameters | 97,146 | 205,960 |
| Validation mean angle | — | 4.8745° |
| Independent mean angle | **5.1002°** | 5.5489° |
| V4 reported Colab two-thread CPU inference | — | 2.969 ms |

The two checkpoints loaded locally with 97,146 and 205,960 parameters respectively. No training or benchmark dataset was downloaded. The independent-test metrics are provenance from existing reports, with a **0.4487°** higher V4 mean. This audit does not rerun the independent test.

## Local timing

Arch Linux x86_64 development host, existing CPU PyTorch and ONNX Runtime, batch one, two CPU threads and 160 iterations per measurement/backend. Each backend ran in its own process. The model-only timings use identical deterministic tensors. The crop-to-gaze timings use the same synthetic BGR frames and synthetic landmarks, with each model’s actual preprocessing. Peak RSS is whole-process including dependencies. Initialization includes the existing V1 runtime validation and, where applicable, reference parity check. It should not be read as a pure model-load comparison.

| Runtime | Model bytes | Init ms | Prepared mean / median / p95 ms | Crop-to-gaze mean / median / p95 ms | Peak RSS MiB / growth over imports |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 ONNX | 420,446 | 263.025 | 1.3693 / 1.3123 / 1.9339 | 2.7008 / 2.5764 / 3.4166 | 329.40 / 49.11 |
| V1 PyTorch | 430,149 | 36.622 | 6.4655 / 6.2002 / 8.3362 | 8.5932 / 8.2988 / 10.3367 | 296.02 / 16.16 |
| V4 ONNX | 1,109,736 | 115.074 | 1.3807 / 1.1700 / 2.4836 | 2.4385 / 2.1185 / 4.3382 | 316.06 / 35.79 |
| V4 PyTorch | 861,015 | 33.676 | 7.5824 / 6.4400 / 13.2413 | 7.1618 / 6.9093 / 9.4820 | 297.80 / 17.83 |

ONNX sizes include required external data. The V4 ONNX package is about 2.64× the size of V1 ONNX. Per-model PyTorch–ONNX max absolute differences were **2.83e-7 rad** for V1 and **2.31e-7 rad** for V4 on identical prepared tensors, and **3.28e-7 rad** and **2.91e-7 rad** respectively on crop fixtures. These are parity checks within each generation. They measure neither accuracy nor equivalence across versions.

Camera-only measured throughput was about 10 FPS on the HP and 30 FPS on the Logitech. The crop-to-gaze results do not include MediaPipe face detection, screen calibration, dwell or GUI rendering. The live launches verified initialization, not controlled camera-to-screen performance or physical Pi throughput.

```bash
.venv/bin/python scripts/benchmark_gazenet_v4.py --threads 2 --repeats 160 --output /tmp/argus-v4-timing.json
```
