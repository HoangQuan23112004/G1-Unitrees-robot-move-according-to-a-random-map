"""Builds the Colab notebooks. The package itself is embedded, so notebook and local code can never drift apart.

  colab_g1_vln_v2.ipynb          data, training, DAgger, evaluation
  colab_g1_language_eval.ipynb   does the trained LoRA use the instruction? (no training)
  colab_g1_experiments.ipynb     what each part of the training recipe is worth, several seeds (vla_policy/experiments.py)
  colab_g1_from_loraB.ipynb      continue loraB on version 2 or on version 1 offices (docs/colab_goi3.md)

    python -m g1_office_vln_vla.build_notebook
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "colab_g1_vln_v2.ipynb"
LANGUAGE_NOTEBOOK = ROOT / "colab_g1_language_eval.ipynb"
EXPERIMENTS_NOTEBOOK = ROOT / "colab_g1_experiments.ipynb"
CONTINUE_NOTEBOOK = ROOT / "colab_g1_from_loraB.ipynb"
SKIP = {"__pycache__", "results", "runs"}


def package_files() -> dict:
    """Archive name -> bytes of everything the notebook carries: the code and the reference files of the tests."""
    paths = [p for p in ROOT.rglob("*.py") if not SKIP & set(p.relative_to(ROOT).parts)] + list((ROOT / "tests" / "golden").glob("*"))
    return {f"{ROOT.name}/{p.relative_to(ROOT).as_posix()}": p.read_bytes() if p.suffix == ".png" else p.read_text(encoding="utf-8").encode() for p in sorted(paths)}


def stale_files(notebook: Path = NOTEBOOK) -> list:
    """Files that differ between the notebook and this folder."""
    text = "".join("".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf-8"))["cells"])
    blob = re.search(r'b64decode\("""\n(.*?)\n"""', text, re.S)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(blob[1]))) as z:
        packed = {n: z.read(n) for n in z.namelist()}
    here = package_files()
    return sorted(n for n in here.keys() | packed.keys() if here.get(n) != packed.get(n))


def package_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in package_files().items():
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return base64.b64encode(buf.getvalue()).decode()


MD, CODE = "markdown", "code"
CELLS = [
    (MD, """
# Unitree G1 — VLN (điều hướng theo chỉ dẫn ngôn ngữ) với VLA pixel-goal, DAgger và Safety Cage

**Nhiệm vụ VLN:** robot nhận một câu chỉ dẫn (ví dụ *"Leave the room, turn left into the hallway, take the second door on the right, stop next to the microwave"*) trong một toà nhà **chưa từng thấy**, chỉ dùng camera RGB-D của mình.

| Tầng | Vai trò |
|---|---|
| **Policy VLA** (Qwen3-VL-4B + LoRA) | Đọc chỉ dẫn, ảnh hiện tại, ảnh quá khứ và bản đồ tự dựng → `GOAL(u,v)`, `TURN_*` hoặc `STOP()` |
| **Bản đồ online** | Depth → lưới chiếm chỗ, biên khám phá, bộ nhớ vật thể đa góc nhìn |
| **Safety Cage** | MPPI + điều kiện rào chắn rời rạc: mô hình chỉ *đề xuất* đích, lệnh tới chân robot phải qua kiểm chứng |
| **Góc nhìn tổng quan** | Camera bám sau lưng G1 + toàn mặt bằng + camera robot + bản đồ của robot |

Chạy lần lượt từ trên xuống với **Runtime → L4 GPU**. Mục 5 quyết định thời gian: `QUICK = True` để thử toàn bộ luồng trước.
"""),
    (CODE, """
#@title 1. Kiểm tra GPU, chọn nơi lưu
import subprocess, os
from pathlib import Path
SAVE_TO_DRIVE = False  #@param {type:"boolean"}
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout)
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
RUNS = Path("/content/drive/MyDrive/g1_vln_runs" if SAVE_TO_DRIVE else "/content/runs")
RUNS.mkdir(parents=True, exist_ok=True)
os.environ.update(RUNS=str(RUNS), MUJOCO_GL="egl", PYTHONPATH="/content")
# Colab không khai báo driver EGL của NVIDIA: thiếu file này MuJoCo/Habitat render bằng CPU, chậm hơn ~15 lần
icd = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
icd.parent.mkdir(parents=True, exist_ok=True)
icd.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}')
print("Kết quả lưu tại:", RUNS)
"""),
    (CODE, """
#@title 2. Cài thư viện, tải mô hình G1 và giải nén mã nguồn dự án
%%PACKAGE%%
!pip install -q mujoco peft bitsandbytes accelerate imageio-ffmpeg mediapy pytest pytest-xdist
!pip install -q -U "transformers>=4.57"
!test -d /content/unitree_mujoco || (git clone -q --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco /content/unitree_mujoco && cd /content/unitree_mujoco && git sparse-checkout set unitree_robots/g1)
!cd /content && python -m pytest -q -n 4 g1_office_vln_vla/tests
"""),
    (CODE, """
#@title 3. Cài Habitat-Sim + ReplicaCAD (cảnh quang thực)
%%bash
set -e
apt-get install -y -qq --no-install-recommends libegl1 libgl1 libglib2.0-0 git-lfs ffmpeg > /dev/null
[ -f /usr/local/bin/micromamba ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba
[ -x /opt/hab_env/bin/python ] || micromamba create -y -q -p /opt/hab_env python=3.9 habitat-sim withbullet headless -c aihabitat -c conda-forge
/opt/hab_env/bin/pip install -q "numpy<2" "pillow==10.4.0" "opencv-python-headless<4.10" scipy trimesh "mujoco<3.4" imageio-ffmpeg ultralytics
git lfs install --skip-repo > /dev/null
if [ ! -f /content/habitat_data/replica_cad/replicaCAD.scene_dataset_config.json ]; then
  mkdir -p /content/habitat_data
  PATH=/opt/hab_env/bin:$PATH /opt/hab_env/bin/python -m habitat_sim.utils.datasets_download --uids replica_cad_dataset --data-path /content/habitat_data --no-replace > /tmp/dl.log 2>&1 || (tail -20 /tmp/dl.log; exit 1)
fi
/opt/hab_env/bin/python -c "import habitat_sim; print('Habitat-Sim', habitat_sim.__version__, 'OK')"
"""),
    (CODE, """
#@title 4. Xem góc nhìn tổng quan (chưa cần train): bộ điều hướng mô-đun
import json, mediapy as media
HAB = "/opt/hab_env/bin/python"
def show(folder, n=2):
    for f in sorted(Path(folder).glob("*.mp4"))[:n]:
        print(f.name); media.show_video(media.read_video(str(f)), fps=8, width=1100)
!cd /content && python -m g1_office_vln_vla.rollout --backend mujoco --split test --policy modular --episodes 1 --videos 1 --out $RUNS/demo
!cd /content && MUJOCO_GL=disable {HAB} -m g1_office_vln_vla.rollout --backend habitat --split test --policy modular --episodes 1 --videos 1 --out $RUNS/demo 2>&1 | grep -v -E "MeshTools|SceneDataset"
show(RUNS / "demo")
"""),
    (CODE, """
#@title 5. Thu dữ liệu từ expert (mỗi văn phòng là một mặt bằng khác nhau)
QUICK = True  #@param {type:"boolean"}
# số bước train: mỗi bước 16 mẫu, khoảng 8 giây trên L4
N_OFFICE, N_HAB, STEPS, N_DAGGER, DAGGER_STEPS, N_EVAL = (30, 9, 100, 40, 40, 24) if QUICK else (240, 75, 800, 150, 240, 45)
TASKS = "--tasks route route route route route object"
# Hai nguồn: robot làm đúng theo nhãn (--policy vla --beta 1.1, không cần mô hình) và expert bị đẩy lệch hướng ngẫu nhiên.
# Dòng SR của "vla" ở đây là trần của mô hình: nếu nó thấp thì nhãn sai, đừng train.
!cd /content && python -m g1_office_vln_vla.rollout --backend mujoco --split train --policy vla --beta 1.1 {TASKS} --episodes {N_OFFICE} --record $RUNS/bc_office --out $RUNS/logs_follow
!cd /content && python -m g1_office_vln_vla.rollout --backend mujoco --split train --seed-offset 1000 --policy expert --perturb 0.2 {TASKS} --episodes {N_OFFICE} --record $RUNS/bc_office --out $RUNS/logs_perturb
!cd /content && MUJOCO_GL=disable {HAB} -m g1_office_vln_vla.rollout --backend habitat --split train --policy vla --beta 1.1 {TASKS} --episodes {N_HAB} --workers 5 --record $RUNS/bc_habitat --out $RUNS/logs_follow 2>&1 | grep -v -E "MeshTools|SceneDataset"
!cd /content && MUJOCO_GL=disable {HAB} -m g1_office_vln_vla.rollout --backend habitat --split train --seed-offset 25 --ep-offset 50 --policy expert --perturb 0.2 {TASKS} --episodes {N_HAB} --workers 5 --record $RUNS/bc_habitat --out $RUNS/logs_perturb 2>&1 | grep -v -E "MeshTools|SceneDataset"
!cd /content && python -m g1_office_vln_vla.rollout --backend mujoco --split val --policy vla --beta 1.1 --episodes 12 --record $RUNS/val --out $RUNS/logs_val
"""),
    (CODE, """
#@title 6. Fine-tune vòng 0 (behaviour cloning, LoRA, bf16)
MODEL = "Qwen/Qwen3-VL-4B-Instruct"  #@param ["Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-2B-Instruct"]
!cd /content && python -m g1_office_vln_vla.vla_policy.train --model {MODEL} --data "$RUNS/bc_office/*.jsonl" "$RUNS/bc_habitat/*.jsonl" --val "$RUNS/val/*.jsonl" --max-steps {STEPS} --no-4bit --out $RUNS/lora0
"""),
    (CODE, """
#@title 7. Hàm chạy policy khép kín: VLA thật sự lái robot
import sys, time
sys.path.insert(0, "/content")
from g1_office_vln_vla.vla_policy.client import RemotePolicy
server = None
def serve(adapter):
    global server
    stop()
    log = open("/tmp/server.log", "w")
    server = subprocess.Popen([sys.executable, "-m", "g1_office_vln_vla.vla_policy.serve", "--model", MODEL, "--adapter", str(adapter), "--no-4bit"], cwd="/content", stdout=log, stderr=subprocess.STDOUT)
    for _ in range(450):
        if server.poll() is not None:
            raise RuntimeError("Server dừng:\\n" + open("/tmp/server.log").read()[-3000:])
        try:
            return print("Server sẵn sàng:", RemotePolicy().status())
        except OSError:
            time.sleep(2)
    raise TimeoutError(open("/tmp/server.log").read()[-3000:])
def stop():
    global server
    if server and server.poll() is None:
        server.terminate(); server.wait()
    server = None
def evaluate(tag, split="test", videos=0, extra=""):
    out = RUNS / f"eval_{tag}"
    !cd /content && python -m g1_office_vln_vla.rollout --backend mujoco --split {split} --policy vla --workers 16 --per-scene 1 --episodes {N_EVAL} --videos {videos} --out {out} {extra}
    if split == "test":
        !cd /content && MUJOCO_GL=disable {HAB} -m g1_office_vln_vla.rollout --backend habitat --split test --policy vla --episodes {max(6, N_EVAL // 3)} --videos {videos} --workers 3 --out {out} {extra} 2>&1 | grep -v -E "MeshTools|SceneDataset"
    print("Độ trễ:", RemotePolicy().status())
serve(RUNS / "lora0")
evaluate("val_round0", split="val")                                      # tập test chỉ dùng một lần, ở mục 9
"""),
    (CODE, """
#@title 8. DAgger: policy tự lái, expert gán nhãn lại các trạng thái nó gặp, rồi train tiếp
ROUNDS = 1
for r in range(1, ROUNDS + 1):
    if r > 1 or not server:
        serve(RUNS / f"lora{r-1}")
    beta = 0.4 / r
    !cd /content && python -m g1_office_vln_vla.rollout --backend mujoco --split train --seed-offset {5000 * r} --policy vla --workers 12 --beta {beta} --tasks route route route object --episodes {N_DAGGER} --record $RUNS/dagger{r} --ep-offset {100 * r} --out $RUNS/logs_dagger{r}
    !cd /content && MUJOCO_GL=disable {HAB} -m g1_office_vln_vla.rollout --backend habitat --split train --seed-offset {37 * r} --policy vla --beta {beta} --episodes {N_DAGGER // 5} --workers 3 --record $RUNS/dagger{r} --ep-offset {100 * r} --out $RUNS/logs_dagger{r} 2>&1 | grep -v -E "MeshTools|SceneDataset"
    stop()
    !cd /content && python -m g1_office_vln_vla.vla_policy.train --model {MODEL} --init $RUNS/lora{r-1} --no-4bit --lr 5e-5 --max-steps {DAGGER_STEPS} --data "$RUNS/bc_office/*.jsonl" "$RUNS/bc_habitat/*.jsonl" "$RUNS/dagger*/*.jsonl" --val "$RUNS/val/*.jsonl" --out $RUNS/lora{r}
    serve(RUNS / f"lora{r}")
    evaluate(f"val_round{r}", split="val")
"""),
    (CODE, """
#@title 9. Đánh giá cuối trên toà nhà chưa thấy + ablation + video tổng quan
serve(RUNS / f"lora{ROUNDS}")
evaluate("final", videos=2)
evaluate("final_no_map", extra="--no-map")
evaluate("final_no_cage", extra="--no-cage")
stop()
!cd /content && python -m g1_office_vln_vla.rollout --backend mujoco --split test --policy modular --per-scene 1 --episodes {N_EVAL} --out $RUNS/eval_modular
!cd /content && MUJOCO_GL=disable {HAB} -m g1_office_vln_vla.rollout --backend habitat --split test --policy modular --episodes {max(6, N_EVAL // 3)} --workers 3 --out $RUNS/eval_modular 2>&1 | grep -v -E "MeshTools|SceneDataset"

import pandas as pd
rows = []
for f in sorted(RUNS.glob("eval_*/metrics_*.json")):
    d = json.loads(f.read_text())
    for task, s in d["summary"].items():
        rows.append(dict(run=f.parent.name[5:], sim=d["args"]["backend"], n=s["episodes"], SR=s.get("sr"), SR_3m=s.get("sr3"), SPL=s.get("spl"), nDTW=s.get("ndtw"), NE_m=s.get("ne_m"), CR=s["cr"]))
display(pd.DataFrame(rows).sort_values(["sim", "run"]))
show(RUNS / "eval_final", 4)
"""),
    (MD, """
**Cách đọc kết quả**
- `SR`: dừng cách đích ≤ 1 m (chặt hơn chuẩn VLN-CE 3 m, xem cột `SR_3m`). `SPL`: có tính độ dài đường. `nDTW`: bám đúng lộ trình trong câu chỉ dẫn. `CR`: tỷ lệ episode có va chạm.
- Với `n` = 24, sai số của SR vào khoảng ±0,1 (1 sigma). Muốn so sánh hai phiên bản, hãy đặt `QUICK = False`.
- Mặc định bộ phát hiện vật thể lấy nhãn từ simulator có thêm nhiễu. Thêm `--detector yolo` vào lệnh Habitat để dùng YOLO-World.
- Dáng đi của G1 trong video là hoạt hình động học; kết quả không nói gì về khả năng giữ thăng bằng của robot thật.
"""),
]


LANGUAGE_CELLS = [
    (MD, """
# VLA có dùng câu chỉ dẫn không? Đo loraB với ba loại câu

Cùng toà nhà, điểm xuất phát, đích và nhiễu cảm biến; chỉ câu chữ thay đổi:

| Loại câu | Ví dụ |
|---|---|
| `full` | *Leave the room, turn left into the hallway, take the second door on the right, and stop next to the sofa.* |
| `label_only` | *Go to the sofa.* |
| `lr_swapped` | câu gốc, đổi chỗ left và right |

**Cách đọc.** Nếu VLA làm theo lộ trình, SR phải giảm khi chỉ còn tên vật hoặc khi đảo trái/phải. So theo cặp *giữa ba loại câu* là kết quả chính.
Văn phòng v2 lặp lại loại phòng nên chỉ lộ trình phân biệt được các vật giống nhau. loraB được train trên văn phòng v1, nên SR thấp ở v2 có thể chỉ do lệch phân bố: đừng so SR giữa v1 và v2.
Các nhóm `unique`, `repeated`, `changed` đã được định trước khi đo.

Chạy lần lượt từ trên xuống, **Runtime → L4 GPU**. Không train gì. Mục 3 là lượt chạy thử Habitat: hỏng thì notebook dừng ở đó, trước các bước tốn GPU.
"""),
    (CODE, """
#@title 1. Kiểm tra GPU, chọn nơi lưu
import json, os, subprocess, sys, time
from pathlib import Path
SAVE_TO_DRIVE = True  #@param {type:"boolean"}
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout)
if SAVE_TO_DRIVE:                                    # Colab ngắt giữa chừng thì chạy lại mục 1-6: các lượt đã xong không chạy lại
    from google.colab import drive
    drive.mount("/content/drive")
RUNS = Path("/content/drive/MyDrive/g1_language_eval" if SAVE_TO_DRIVE else "/content/language_eval")
RUNS.mkdir(parents=True, exist_ok=True)
os.environ.update(RUNS=str(RUNS), MUJOCO_GL="egl", PYTHONPATH="/content")
# Colab không khai báo driver EGL của NVIDIA: thiếu file này mô phỏng render bằng CPU, chậm hơn ~15 lần
icd = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
icd.parent.mkdir(parents=True, exist_ok=True)
icd.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}')
def sh(cmd):
    \"\"\"Chạy lệnh, in kết quả ngay, dừng notebook nếu lệnh hỏng.\"\"\"
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], cwd="/content", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "MeshTools" not in line and "SceneDataset" not in line:
            print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"lệnh hỏng (mã {p.returncode}): {cmd}")
print("Kết quả lưu tại:", RUNS)
"""),
    (CODE, """
#@title 2. Cài thư viện, tải mô hình G1, giải nén mã nguồn và chạy test
%%PACKAGE%%
sh("pip install -q mujoco peft bitsandbytes accelerate imageio-ffmpeg pytest pytest-xdist && pip install -q -U 'transformers>=4.57'")
sh("test -d unitree_mujoco || (git clone -q --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_mujoco && cd unitree_mujoco && git sparse-checkout set unitree_robots/g1)")
sh("python -c 'import cv2; assert cv2.__version__[0] == \\"4\\", cv2.__version__'")      # OpenCV 5 vẽ tên vật bằng phông khác lúc train LoRA
sh("python -m pytest -q -n 4 g1_office_vln_vla/tests")
"""),
    next((k, c.replace("#@title 3. Cài Habitat-Sim + ReplicaCAD (cảnh quang thực)", "#@title 3a. Cài Habitat-Sim + ReplicaCAD")) for k, c in CELLS if "#@title 3." in c),
    (CODE, """
#@title 3b. Chạy thử Habitat với các tuỳ chọn mới (chưa từng chạy trên máy nào): hỏng thì dừng ở đây
HAB = "MUJOCO_GL=disable /opt/hab_env/bin/python -m g1_office_vln_vla.rollout --backend habitat --split train --policy modular --episodes 1 --per-scene 1 --workers 1"
for tag, extra in (("yield", ""), ("fixed", "--people-fixed --barrier none"), ("wording", "--wording label_only --map-parts geometry")):
    sh(f"{HAB} --steps 120 {extra} --out /content/smoke/{tag}")
    d = json.loads(Path(f"/content/smoke/{tag}/metrics_habitat_train_modular.json").read_text())
    e = d["episodes"][0]
    assert not d["failed"] and e["min_human_m"] < 99 and "human_near_steps" in e and e["same_kind"] >= 1 and e["path_m"] > 0.5, e
    print(tag, "OK:", {k: e[k] for k in ("instruction", "steps", "path_m", "min_human_m", "human_near_steps", "collisions", "same_kind")})
"""),
    (CODE, """
#@title 4. Lấy loraB (file g1_loraB.tgz trong thư mục checkpoints trên máy, khoảng 100 MB)
LORA_TGZ = "/content/drive/MyDrive/g1_loraB.tgz"  #@param {type:"string"}
import tarfile
tgz = Path(LORA_TGZ)
if not tgz.exists():
    from google.colab import files
    print("Không thấy", tgz, "- hãy chọn file g1_loraB.tgz trên máy")
    tgz = Path("/content") / next(iter(files.upload()))
with tarfile.open(tgz) as t:
    t.extractall("/content/lora", filter="data")
LORA = next(Path("/content/lora").rglob("adapter_config.json")).parent
print(LORA, json.loads((LORA / "adapter_config.json").read_text())["base_model_name_or_path"])
"""),
    (CODE, """
#@title 5. Bật VLA và chạy thử trên 2 văn phòng val
sys.path.insert(0, "/content")
from g1_office_vln_vla.vla_policy.client import RemotePolicy
def alive():
    try:
        return RemotePolicy().status()
    except OSError:
        return None
if not alive():
    server = subprocess.Popen([sys.executable, "-m", "g1_office_vln_vla.vla_policy.serve", "--adapter", str(LORA), "--no-4bit"], cwd="/content", stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)
    end = time.time() + 900
    while not alive():
        if server.poll() is not None or time.time() > end:
            raise RuntimeError("Server không chạy:\\n" + open("/tmp/server.log").read()[-3000:])
        time.sleep(2)
print("Server:", alive())
sh("python -m g1_office_vln_vla.language_ablation --split val --policy vla --n 2 --workers 6 --out /content/smoke/vla")
rows = json.loads(Path("/content/smoke/vla/language_val_vla_v1.json").read_text())["episodes"]
assert sum(r["invalid_actions"] for r in rows) <= 3, "VLA trả lời sai cú pháp: LoRA hoặc prompt không khớp"
print("OK. Độ trễ:", alive())
"""),
    (CODE, """
#@title 6. Đo chính: văn phòng test 3000 trở đi (chưa từng dùng), v1 rồi v2
N = 100  #@param {type:"integer"}
WORKERS = 16  #@param {type:"integer"}
for version in (1, 2):
    t = time.time()
    sh(f"python -m g1_office_vln_vla.language_ablation --split test --seed-offset 2000 --n {N} --office-version {version} --policy vla --workers {WORKERS} --out $RUNS | tr '\\\\r' '\\\\n' | grep -v episodes,")
    print(f"=== v{version}: {(time.time() - t) / 60:.0f} phút. Độ trễ:", alive())
"""),
    (CODE, """
#@title 7. Gói kết quả để tải về
sh("nvidia-smi --query-gpu=name --format=csv,noheader > $RUNS/gpu.txt; cd $RUNS && tar czf /content/g1_language_eval.tgz *.json *.jsonl gpu.txt && ls -la /content/g1_language_eval.tgz")
if alive():
    server.terminate(); server.wait()
from google.colab import files
files.download("/content/g1_language_eval.tgz")
"""),
]
EXPERIMENT_CELLS = [
    (MD, """
# Từng phần của quy trình huấn luyện đáng giá bao nhiêu? Nhiều seed

| Nhóm | Câu hỏi | Giờ L4 nếu chạy riêng, 3 seed |
|---|---|---|
| `map` | Mô hình được **train riêng** cho từng kiểu ảnh bản đồ: đủ, bỏ tên vật, bỏ vết đường, chỉ tường, không bản đồ | 28 (3 kiểu: 17) |
| `labels` | Cùng lượt lái, nhãn lỗi của vòng đầu và nhãn đã sửa | 11 |
| `dagger` | Train tiếp với dữ liệu DAgger và train tiếp cùng số bước không có nó; kèm ba loại câu | 17 |
| `guard` | Cùng mô hình, tắt chống quay vòng | 7 |

Chạy cả bốn nhóm: 47 giờ, ít hơn tổng các dòng vì mô hình gốc dùng chung. Giờ là ước tính từ nhật ký lần train trước. Mỗi seed là một bộ so sánh trọn vẹn, nên dừng sau seed bất kỳ vẫn dùng được kết quả.
Chỉ dùng văn phòng, không có Habitat. Số bước train cố định trước, không chọn mô hình theo kết quả. Đo trên văn phòng test 4000–4099.
Colab ngắt thì chạy lại từ đầu notebook: mô hình và phép đo đã xong nằm trên Drive và được bỏ qua; dữ liệu ảnh nằm trên ổ tạm nên phải thu lại.

**Lượt đầu là chạy thử** (đã chọn sẵn ở mục 4): nhóm `dagger`, seed 0, kèm loraB đo trên cùng văn phòng. Khoảng 6,1 giờ L4, cộng khoảng 0,5 giờ cài đặt và mục 5.
Quy ước ghi trước khi có kết quả nằm ở đầu file `vla_policy/experiments.py`: đã đưa số vào bài thì chạy cả seed 1 và 2 dù seed 0 cao hay thấp, và báo đủ mọi seed.

**Notebook không tự trả GPU được.** Xong việc phải bấm **Runtime → Disconnect and delete runtime**, nếu không Colab vẫn trừ tiền.
"""),
    *[(k, c.replace("g1_language_eval", "g1_experiments").replace("mục 1-6: các lượt đã xong", "từ mục 1: các phần đã xong")) for k, c in LANGUAGE_CELLS[1:3]],
    next((k, c.replace("#@title 4. Lấy loraB", "#@title 3. Lấy loraB")) for k, c in LANGUAGE_CELLS if "#@title 4." in c),
    (CODE, """
#@title 4. Chọn nhóm và xem thời gian (chưa chạy gì)
GROUPS = "dagger"  #@param ["map", "labels", "dagger", "guard", "map dagger", "map labels dagger guard"] {allow-input: true}
MAPS = "full no_labels none"  #@param ["full none", "full no_labels none", "full no_labels no_trail geometry none"] {allow-input: true}
SEEDS = "0"  #@param {type:"string"}
OFFICE_VERSION = 2  #@param [1, 2] {type:"raw"}
CMD = f"python -m g1_office_vln_vla.vla_policy.experiments --groups {GROUPS} --maps {MAPS} --seeds {SEEDS} --office-version {OFFICE_VERSION} --baseline {LORA}"
EXP = CMD + " --runs $RUNS"
sh(EXP + " --list")
"""),
    (CODE, """
#@title 5. Chạy thử mọi bước với lượng rất nhỏ, trên văn phòng val (khoảng 20 phút): hỏng thì dừng ở đây
sh(CMD + " --quick --runs /content/quick")
left = subprocess.run(["bash", "-c", CMD + " --quick --runs /content/quick --list"], cwd="/content", capture_output=True, text=True).stdout
assert left.split()[0] == "0.0", "Chạy lại vẫn còn việc:\\n" + left
sh("du -sh /content/data_quick /content/quick; df -h /content | tail -1")
"""),
    (CODE, """
#@title 6. Chạy thật (ở nền, nên mất kết nối trình duyệt không làm dừng)
log = RUNS / "log_experiments.txt"
assert subprocess.run(["pgrep", "-f", "vla_policy.experiments"], capture_output=True).returncode, "Lượt trước vẫn đang chạy: xem log_experiments.txt"
job = subprocess.Popen(["bash", "-c", f"exec {EXP} >> {log} 2>&1"], cwd="/content", start_new_session=True)
while job.poll() is None:
    time.sleep(60)
    print("\\r" + time.strftime("%H:%M ") + log.read_text().strip().split("\\n")[-1][:150], end="", flush=True)
print("\\n" + log.read_text()[-4000:])
print("\\n" + "#" * 78 + "\\n##  ĐÃ DỪNG. GPU VẪN ĐANG TÍNH TIỀN: bấm Runtime > Disconnect and delete runtime  ##\\n" + "#" * 78)
assert job.returncode == 0, "Có phần bị hỏng: xem các dòng ở trên, rồi chạy lại mục này"
"""),
    (CODE, """
#@title 7. Báo cáo (chạy được bất cứ lúc nào, kể cả khi chưa xong) và chỗ robot dừng khi hỏng
sh(EXP + " --report")
sh("for f in $RUNS/eval_*/metrics_mujoco_test_vla.json; do python -m g1_office_vln_vla.failures $f; done")
print("\\nXong việc: bấm Runtime > Disconnect and delete runtime để ngừng tính tiền.")
"""),
]
CONTINUE_CELLS = [
    (MD, """
# Train tiếp từ loraB: văn phòng phiên bản 2 so với phiên bản 1

Hai mô hình cùng bắt đầu từ loraB, train thêm 240 bước với cùng số mẫu và cùng số thứ tự văn phòng. Chỉ khác phiên bản văn phòng. Kế hoạch, quy tắc và giới hạn: `docs/colab_goi3.md`.

| Bước | Phút trên L4 (ước tính) |
|---|---|
| Đo loraB trên test 5000–5199 | 31 |
| Thu dữ liệu: thầy lái và DAgger, hai phiên bản | 86 |
| Train hai mô hình | 54 |
| Val 900–929, chỉ để bắt lỗi kỹ thuật | 9 |
| Đo hai mô hình trên test 5000–5199 | 62 |

Khoảng 4 giờ cho một seed, cộng khoảng 0,5 giờ cài đặt và chạy thử. Chuỗi tự dừng khi tốc độ đo được cho thấy cả seed vượt `MAX_HOURS`.
Colab ngắt thì chạy lại từ đầu notebook: phần đã xong nằm trên Drive và được bỏ qua, ảnh train được thu lại.

**Notebook không tự trả GPU được.** Xong việc phải bấm **Runtime → Disconnect and delete runtime**, nếu không Colab vẫn trừ tiền.
"""),
    *[(k, c.replace("g1_experiments", "g1_from_loraB")) for k, c in EXPERIMENT_CELLS[1:4]],
    (CODE, """
#@title 4. Xem các bước và thời gian (chưa chạy gì)
SEEDS = "0"  #@param {type:"string"}
MAX_HOURS = 6.5  #@param {type:"number"}
CMD = f"python -m g1_office_vln_vla.vla_policy.experiments --groups continue --seeds {SEEDS} --baseline {LORA}"
EXP = CMD + f" --runs $RUNS --max-hours {MAX_HOURS}"
sh(EXP + " --list")
"""),
    *[(k, c.replace('sh(CMD + " --quick --runs /content/quick")', 'sh(CMD + f" --quick --runs /content/quick --max-hours {MAX_HOURS}")').replace("$RUNS/eval_*/", "$RUNS/eval_*_full/"))
      for k, c in EXPERIMENT_CELLS[5:]],
    (CODE, """
#@title 8. (Chỉ khi định thay loraB) Có quên văn phòng phiên bản 1 không? Khoảng 26-41 phút
MODEL = ""  #@param {type:"string"}
if MODEL:
    sh(f"python -m g1_office_vln_vla.vla_policy.experiments --groups forget --models {MODEL} --baseline {LORA} --runs $RUNS")
"""),
]
NOTEBOOKS = {NOTEBOOK: CELLS, LANGUAGE_NOTEBOOK: LANGUAGE_CELLS, EXPERIMENTS_NOTEBOOK: EXPERIMENT_CELLS, CONTINUE_NOTEBOOK: CONTINUE_CELLS}


def write(path: Path, source: list) -> None:
    blob = "\n".join(textwrap.wrap(package_b64(), 200))
    unpack = f'import base64, io, zipfile\nzipfile.ZipFile(io.BytesIO(base64.b64decode("""\n{blob}\n"""))).extractall("/content")'
    cells = []
    for i, (kind, src) in enumerate(source):
        src = src.strip("\n").replace("%%PACKAGE%%", unpack)
        if "\n%%bash\n" in src:                                          # a cell magic must be the first line
            title, rest = src.split("\n%%bash\n", 1)
            src = "%%bash\n" + title + "\n" + rest
        c = dict(cell_type=kind, id=f"cell{i}", metadata={}, source=src.splitlines(keepends=True))
        if kind == CODE:
            c.update(outputs=[], execution_count=None, metadata={"cellView": "form"} if i == 2 else {})
        cells.append(c)
    nb = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]), kernelspec=dict(name="python3", display_name="Python 3")))
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(path, f"{path.stat().st_size / 1024:.0f} KB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report whether the notebooks are out of date")
    if ap.parse_args().check:
        stale = sorted({f for nb in NOTEBOOKS for f in stale_files(nb)})
        sys.exit("notebooks are out of date: " + ", ".join(stale) if stale else 0)
    for path, source in NOTEBOOKS.items():
        write(path, source)


if __name__ == "__main__":
    main()
