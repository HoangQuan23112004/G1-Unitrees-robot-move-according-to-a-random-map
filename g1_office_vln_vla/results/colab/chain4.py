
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

while not os.path.exists(f"{R}/done_test_nocage"): time.sleep(5)
time.sleep(15)
serve(open(f"{R}/best.txt").read().strip())
run("test_noguard", OFF.replace("16", "10") + f"--split test --per-scene 1 --episodes 45 --policy vla --no-loop-guard --out {R}/test_noguard")
stop(); print("ABLATION DONE", flush=True)
