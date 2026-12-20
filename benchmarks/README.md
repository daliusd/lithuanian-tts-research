# CPU benchmarks

Machine: 2019 MacBook Pro, **Intel Core i7-8569U** (4 cores / 8 threads, 2.8 GHz), 16 GB RAM, no GPU.
Text: the *Mažasis princas* excerpt in [`texts/`](../texts) (8 lines, ~70 words, ~34 s of speech).
Times include starting the program and loading the model, so they are worst-case per call.
RTF (real-time factor) = generation time ÷ audio length. Below 1.0 is faster than real time.

| Step / engine | Time | Audio | RTF | Notes |
|---|---:|---:|---:|---|
| kirtis stress marking (ensemble) | 9.4 s | – | – | first run also downloads models (~1 min) |
| Piper Reginutė | 3.0 s | 33.5 s | 0.09 | offline |
| Piper Ingutė | 3.0 s | 35.9 s | 0.08 | offline |
| sherpa-onnx Ingutė | 3.4 s | 34.8 s | 0.10 | offline, same engine as Android |
| LIEPA Regina | 1.6 s | 34.0 s | 0.05 | offline, 2015 unit selection |
| SpeechT5 (VoxPopuli LT) | 51.3 s | 53.4 s | 0.96 | offline, PyTorch |
| edge-tts Leonas | 2.7 s | 47.0 s | – | network round trip, not local compute |

**A CPU is enough for synthesis.** Piper produces about 11 seconds of speech per second on a
five-year-old laptop. That's fine for videos, audiobooks and home assistants, even on a Raspberry Pi
class device for short phrases. Only *training* new voices needs a GPU (see [`training/`](../training)).

Reproduce: `bash benchmarks/bench.sh` (adjust the paths at the top).
