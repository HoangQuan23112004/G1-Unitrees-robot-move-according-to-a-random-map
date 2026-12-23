
import subprocess, sys, time, os
sys.path.insert(0, "/content")
from g1_office_vln_vla.vla_policy.client import RemotePolicy
R = "/content/runs"
OFF = "python -m g1_office_vln_vla.rollout --backend mujoco --workers 16 "
HAB = "MUJOCO_GL=disable /opt/hab_env/bin/python -m g1_office_vln_vla.rollout --backend habitat --workers 5 "
TR = "HF_HUB_DISABLE_PROGRESS_BARS=1 PYTORCH_ALLOC_CONF=expandable_segments:True python -m g1_office_vln_vla.vla_policy.train --no-4bit --batch 8 --accum 2 --save-every 100 "
srv = None
def run(tag, *cmds):
    """Commands of one stage run side by side; finished stages are skipped on restart."""
    if os.path.exists(f"{R}/done_{tag}"): return
    t = time.time(); ps = [(i, subprocess.Popen(c, shell=True, cwd="/content", stdout=open(f"{R}/log_{tag}_{i}.txt", "w"), stderr=subprocess.STDOUT)) for i, c in enumerate(cmds)]
    codes = [p.wait() for _, p in ps]
    print(f"[{time.strftime('%H:%M')}] {tag} codes={codes} {(time.time()-t)/60:.1f} min", flush=True)
    for i, _ in ps:
        for l in open(f"{R}/log_{tag}_{i}.txt").read().replace("\r", "\n").split("\n"):
            if any(k in l for k in ("sr=", "samples recorded", "WARNING", "failed", '"val', "pixel_error", "same_type", "stop_recall", "loss_last")): print("   ", l[:330], flush=True)
    if any(codes): sys.exit(f"stage {tag} failed")
    open(f"{R}/done_{tag}", "w").close()
def serve(a):
    global srv
    stop(); srv = subprocess.Popen([sys.executable, "-m", "g1_office_vln_vla.vla_policy.serve", "--no-4bit", "--adapter", f"{R}/{a}"], cwd="/content", stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(200):
        if srv.poll() is not None: sys.exit("server died\n" + open("/tmp/server.log").read()[-2000:])
        try: return print("server", RemotePolicy().status(), flush=True)
        except OSError: time.sleep(2)
    sys.exit("server timeout")
def stop():
    global srv
    if srv: print("latency", RemotePolicy().status(), flush=True); srv.terminate(); srv.wait(); srv = None

import json
T6 = "--tasks route route route route route object "
run("col2", OFF.replace("16", "6") + "--split train --seed-offset 200 --policy vla --beta 1.1 " + T6 + f"--episodes 240 --record {R}/bc2 --out {R}/logs_c2a",
            OFF.replace("16", "4") + "--split train --seed-offset 300 --policy expert --perturb 0.2 " + T6 + f"--episodes 180 --record {R}/bc2 --out {R}/logs_c2b",
            HAB.replace("5", "3") + "--split train --policy vla --beta 1.1 " + T6 + f"--episodes 75 --record {R}/bc2hab --out {R}/logs_c2c",
            HAB.replace("5", "2") + "--split train --policy expert --perturb 0.2 --seed-offset 25 --ep-offset 50 " + T6 + f"--episodes 45 --record {R}/bc2hab --out {R}/logs_c2d",
            OFF.replace("16", "2") + f"--split val --policy vla --beta 1.1 --episodes 12 --record {R}/valb --out {R}/logs_valb")
run("trainA", TR + f"--init {R}/lora0 --lr 8e-5 --max-steps 400 --data '{R}/bc2/*.jsonl' '{R}/bc2hab/*.jsonl' --val '{R}/valb/*.jsonl' --out {R}/loraA")
VAL = OFF + "--split val --policy vla --per-scene 1 --episodes 30 "
serve("loraA")
run("valA", VAL + f"--videos 1 --out {R}/valA")
run("dagB", OFF.replace("16", "12") + f"--split train --seed-offset 6000 --policy vla --beta 0.25 {T6} --episodes 150 --record {R}/daggerB --ep-offset 200 --out {R}/logs_dB",
            HAB + f"--split train --seed-offset 37 --policy vla --beta 0.25 {T6} --episodes 45 --record {R}/daggerB --ep-offset 200 --out {R}/logs_dB")
stop()
run("trainB", TR + f"--init {R}/loraA --lr 5e-5 --max-steps 240 --data '{R}/daggerB/*.jsonl' '{R}/bc2hab/*.jsonl' '{R}/bc2/office_102*.jsonl' --val '{R}/valb/*.jsonl' --out {R}/loraB")
serve("loraB")
run("val1", VAL + f"--out {R}/valB")
sr = {k: json.load(open(f"{R}/val{k}/metrics_mujoco_val_vla.json"))["summary"]["route"] for k in "AB"}
best = max(sr, key=lambda k: (sr[k]["sr"], sr[k]["spl"]))                 # model choice uses the val offices only
print("val SR/SPL:", {k: (v["sr"], v["spl"]) for k, v in sr.items()}, "-> lora" + best, flush=True)
open(f"{R}/best.txt", "w").write(f"lora{best}")
if best != "B": serve(f"lora{best}")
MO = OFF.replace("16", "12") + "--split test --per-scene 1 --episodes 45 "
HO = HAB + "--split test --per-scene 3 --episodes 24 "
run("test_vla", MO + f"--policy vla --videos 2 --out {R}/test_vla", HO + f"--policy vla --videos 2 --out {R}/test_vla")
run("test_nomap", MO + f"--policy vla --no-map --out {R}/test_nomap", HO + f"--policy vla --no-map --out {R}/test_nomap")
run("test_nocage", MO + f"--policy vla --no-cage --out {R}/test_nocage", HO + f"--policy vla --no-cage --out {R}/test_nocage")
stop()
run("test_ref", MO + f"--policy modular --out {R}/test_ref", HO + f"--policy modular --out {R}/test_ref")
print("FINAL TEST DONE", flush=True)
