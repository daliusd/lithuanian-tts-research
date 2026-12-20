"""Ingutė via sherpa-onnx (the engine behind the Android SherpaTTS app).
usage: sherpa_tts.py MODEL_DIR TEXT.txt OUT.wav
MODEL_DIR holds lt_LT-ingute-medium.onnx, tokens.txt and espeak-ng-data/.
Needs sherpa-onnx<1.14 (2.x fails on these voices) and no .onnx.json next to the model.
"""
import sys, sherpa_onnx, soundfile as sf
d, text_path, out = sys.argv[1:4]
cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
    vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=f"{d}/lt_LT-ingute-medium.onnx",
        tokens=f"{d}/tokens.txt", data_dir=f"{d}/espeak-ng-data"), num_threads=4))
tts = sherpa_onnx.OfflineTts(cfg)
a = tts.generate(open(text_path, encoding="utf-8").read(), sid=0, speed=1/1.15)
sf.write(out, a.samples, a.sample_rate)
print("ok", len(a.samples)/a.sample_rate)
