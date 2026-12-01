# GPU guard (NVML, 0.5 s samples). Kills pipeline jobs if mem > 22000 MiB (~90% of 24467)
# or the 120 s rolling-average GPU utilisation exceeds 90%.
import pynvml, time, subprocess, collections
L = "gpu_guard.log"
KILL = ["pkill", "-f", r"^[^ ]*venv/bin/python[0-9.]* scripts/"]
pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
win = collections.deque(maxlen=240); k = 0
def log(s):
    with open(L, "a") as f: f.write(time.strftime("%H:%M:%S ") + s + "\n")
while True:
    u = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
    m = pynvml.nvmlDeviceGetMemoryInfo(h).used // 2**20
    win.append(u); avg = sum(win) / len(win); k += 1
    if k % 10 == 0: log(f"mem={m}MiB util={u}% avg120s={int(avg)}%")
    if m > 22000:
        log("MEM LIMIT HIT"); subprocess.run(KILL)
    if len(win) == win.maxlen and avg > 90:
        log("UTIL AVG LIMIT HIT"); subprocess.run(KILL); win.clear()
    time.sleep(0.5)
