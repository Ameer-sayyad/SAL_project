import glob, os, re, numpy as np, pandas as pd, soundfile as sf
SRC = "data/tedlium3_raw/extracted/test"
OUT = "data/tedlium3_raw/segments"; os.makedirs(OUT, exist_ok=True)
rows = []; long_ = 0
for stm in sorted(glob.glob(f"{SRC}/*.stm")):
    talk = os.path.basename(stm)[:-4]
    audio, sr = sf.read(f"{SRC}/{talk}.sph", dtype="float32"); assert sr == 16000
    if audio.ndim > 1: audio = audio.mean(1)
    for i, l in enumerate(open(stm, encoding="utf-8")):
        if l.startswith(";;"): continue
        p = l.strip().split(None, 6)
        if len(p) < 7: continue
        txt = p[6]
        if "inter_segment_gap" in txt or txt.strip() == "ignore_time_segment_in_scoring": continue
        t0, t1 = float(p[3]), float(p[4])
        txt = re.sub(r"<unk>", " ", txt); txt = re.sub(r"\s+'", "'", txt); txt = re.sub(r"\s+", " ", txt).strip()
        if not txt: continue
        if t1 - t0 > 30: long_ += 1
        sid = f"{talk}_{int(round(t0*1000)):08d}"; wav = f"{OUT}/{sid}.wav"
        sf.write(wav, audio[int(t0*sr):int(t1*sr)], sr)
        rows.append(dict(sample_id=sid, ground_truth=txt, audio_path=wav, dur=round(t1 - t0, 2)))
m = pd.DataFrame(rows); m[["sample_id", "ground_truth", "audio_path"]].to_csv("data/tedlium3_raw/manifest.csv", index=False)
print("segments:", len(m), "| >30s:", long_, "| dur mean/max: %.1f/%.1f s" % (m.dur.mean(), m.dur.max()))
print(m.head(3).to_string())
