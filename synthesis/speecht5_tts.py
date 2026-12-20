"""SpeechT5 fine-tuned on Lithuanian VoxPopuli (hobby quality; MIT).
usage: speecht5_tts.py HF_REPO TEXT.txt XVECTORS.parquet OUT.wav
XVECTORS: Matthijs/cmu-arctic-xvectors validation parquet (speaker 7306 used).
"""
import sys, re, numpy as np, torch, pyarrow.parquet as pq, soundfile as sf
from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Tokenizer
repo, text_path, xvec_path, out = sys.argv[1:5]
tok = SpeechT5Tokenizer.from_pretrained(repo)
model = SpeechT5ForTextToSpeech.from_pretrained(repo, use_safetensors=True)
voc = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
emb = torch.tensor(np.array(pq.read_table(xvec_path).column("xvector")[7306].as_py()), dtype=torch.float32).unsqueeze(0)
text = open(text_path, encoding="utf-8").read().strip()
parts = [p for p in re.split(r"(?<=[.!?])\s+", text) if p]
chunks = []
for p in parts:
    ids = tok(p.lower(), return_tensors="pt")["input_ids"]
    with torch.no_grad():
        chunks.append(model.generate_speech(ids, emb, vocoder=voc).numpy())
    chunks.append(np.zeros(int(16000*0.35), dtype=np.float32))
sf.write(out, np.concatenate(chunks), 16000)
print("ok")
