"""Build colab/camelyon17_d4s_colab.ipynb: a self-contained notebook (code embedded, MD5-verified against the
registered protocol). Usage: python -I make_camelyon_notebook.py <research_root>"""
import json
import os
import sys

R = sys.argv[1]
C = os.path.join(R, "d4s_study", "code")
PROTO = json.load(open(os.path.join(R, "d4s_study", "protocols", "camelyon17_protocol.json")))
EXPECT = PROTO["code_md5"]
FILES = ["d4lib.py", "d4s_methods.py", "camelyon_d4s.py", "d4s_chosen_config.json"]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md(f"""
# Camelyon17-WILDS natural hospital shift: label-free conformal prediction (researcher-run Colab notebook)

**Purpose.** This is the second natural-shift evaluation for the paper. It tests whether the dermatology finding replicates on histopathology from different hospitals. The finding: label-free conformal methods that adapt normalisation lose coverage under a real site shift. The protocol was **registered on {PROTO['registered_utc']}** before any Camelyon17 data were seen (`d4s_study/protocols/camelyon17_protocol.json`, MD5 `36a4c42bf824f5708420179ee87ef79c`).

**Integrity rule.** No Camelyon17 result exists until this notebook has run. Do not edit the embedded code or settings marked *registered*: the MD5 check cell stops the run if the code differs from the registered version.

### Before you start
1. **Runtime → Change runtime type → T4 GPU** (or any GPU). The GPU is used for training. The evaluation uses the registered CPU code.
2. **Run all cells top to bottom** (Runtime → Run all). The Drive cell asks you to authorise access to *your own* Drive; results, checkpoints and logs are saved in `MyDrive/research_camelyon17_d4s/`.
3. **If Colab disconnects** (free sessions end after idle time or about 12 h), reconnect and **Run all** again. Every step skips finished work: the dataset, checkpoints and each finished evaluation draw.

### Expected time on Colab free tier
These are estimates, from a smoke test on random data in a 2-vCPU workspace.

| Step | Time |
|---|---|
| Download + subsample (10.7 GB) | about 30–90 min |
| Training, 3 seeds × 10 epochs | about 5–15 min on a T4; CPU is far slower |
| Evaluation, 3 seeds × 60 draws | about 90–120 s per draw on 2 vCPU, so about 4.5–6 h in total, resumable across sessions |

### When finished
The last cell downloads `camelyon17_results_bundle.zip` (results, logs, environment record, checksums). Copy it into `F:\\research\\d4s_study\\results\\camelyon\\`. Model checkpoints and the subsampled dataset stay in your Drive folder; their MD5s are in the bundle.

*Not tested end-to-end:* the download step could not be run from the project's workspace (Hugging Face is blocked there). Training, evaluation, resume and summary were smoke-tested on random data.
"""),
    code("""
# Settings. RES, PER_HOSPITAL, EPOCHS, DRAWS and SEEDS are *registered*; change only USE_DRIVE / OUT_DIR if needed.
USE_DRIVE = True                       # False keeps everything in /content (lost on disconnect)
OUT_DIR = '/content/drive/MyDrive/research_camelyon17_d4s' if USE_DRIVE else '/content/camelyon_out'
DATA_ROOT = '/content/data'            # 10.7 GB download; local disk, re-downloaded only if the npz is missing
RES, PER_HOSPITAL, EPOCHS, DRAWS, SEEDS = 32, 12000, 10, 10, (0, 1, 2)
CODE_DIR = '/content/d4s_code'
"""),
    code("""
import os
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')       # you authorise this in the pop-up; only your own Drive is used
for sub in ('', 'logs', 'checkpoints', 'results'):
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)
os.makedirs(os.path.join(CODE_DIR, 'third_party', 'medmnistc_corruptions'), exist_ok=True)
print('outputs ->', OUT_DIR)
"""),
    code("""
# Environment record + the WILDS loader (the only package installed; it lives in the Colab VM only)
!nvidia-smi --query-gpu=name,memory.total --format=csv || echo "NO GPU: training will be very slow"
!pip -q install wilds==2.0.1
import json, platform, subprocess, torch, torchvision, numpy, time
env = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'python': platform.python_version(),
       'torch': torch.__version__, 'torchvision': torchvision.__version__, 'numpy': numpy.__version__,
       'cuda': torch.cuda.is_available(), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       'cpu_count': os.cpu_count(),
       'wilds': subprocess.run(['pip', 'show', 'wilds'], capture_output=True, text=True).stdout.split('\\n')[1]}
json.dump(env, open(os.path.join(OUT_DIR, 'logs', f"env_{env['utc'].replace(':', '')}.json"), 'w'), indent=1)
env
"""),
    md("### Embedded project code (registered versions; do not edit)"),
]
for f in FILES:
    txt = open(os.path.join(C, f)).read()
    assert "\r" not in txt
    cells.append(code(f"%%writefile {{CODE_DIR}}/{f}\n" + txt))
cells.append(code("""%%writefile {CODE_DIR}/third_party/medmnistc_corruptions/registry.py
# Stub: Camelyon17 uses no MedMNIST-C corruptions; d4lib.py imports this name at load time.
CORRUPTIONS_DS = {}
"""))
cells.append(code("""
open(f'{CODE_DIR}/third_party/medmnistc_corruptions/__init__.py', 'w').close()
import hashlib
EXPECT = """ + json.dumps(EXPECT) + """
for f, h in EXPECT.items():
    p = os.path.join(CODE_DIR, f); b = open(p, 'rb').read()
    # %%writefile drops a file's final newline: accept the bytes as written or with it restored, keep the match
    b = next((c for c in (b, b + b'\\n', b.rstrip(b'\\n')) if hashlib.md5(c).hexdigest() == h), b)
    open(p, 'wb').write(b)
    got = hashlib.md5(b).hexdigest()
    print(f, got, 'OK' if got == h else 'MISMATCH')
    assert got == h, f'{f} differs from the registered version: stop and re-download this notebook'
open(os.path.join(OUT_DIR, 'logs', 'code_md5_verified.txt'), 'w').write(json.dumps(EXPECT, indent=1))
"""))
cells.append(md("### 1. Download Camelyon17-WILDS and subsample (skipped if `camelyon_32.npz` is already in your Drive folder)"))
cells.append(code("""
!cd {CODE_DIR} && python -I camelyon_d4s.py prepare --out "{OUT_DIR}" --root {DATA_ROOT} --res {RES} --per_hospital {PER_HOSPITAL}
"""))
cells.append(md("### 2. Train three ResNet-18 models (GPU; skips seeds whose checkpoint exists)"))
cells.append(code("""
for s in SEEDS:
    !cd {CODE_DIR} && python -I camelyon_d4s.py train --out "{OUT_DIR}" --res {RES} --seed {s} --epochs {EPOCHS}
"""))
cells.append(md("### 3. Evaluate all methods (CPU, resumable draw by draw; re-run this cell after any disconnect)"))
cells.append(code("""
for s in SEEDS:
    !cd {CODE_DIR} && python -I camelyon_d4s.py evaluate --out "{OUT_DIR}" --res {RES} --seed {s} --draws {DRAWS}
"""))
cells.append(md("### 4. Summary table and results bundle"))
cells.append(code("""
!cd {CODE_DIR} && python -I camelyon_d4s.py summary --out "{OUT_DIR}" --res {RES}
import glob, zipfile
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''): h.update(blk)
    return h.hexdigest()
big = sorted(glob.glob(os.path.join(OUT_DIR, 'checkpoints', '*.pt'))) + sorted(glob.glob(os.path.join(OUT_DIR, '*.npz')))
open(os.path.join(OUT_DIR, 'logs', 'large_file_md5.txt'), 'w').write('\\n'.join(f'{md5f(p)}  {os.path.basename(p)}' for p in big) + '\\n')
z = '/content/camelyon17_results_bundle.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for sub in ('results', 'logs'):
        for p in glob.glob(os.path.join(OUT_DIR, sub, '*')):
            zf.write(p, os.path.join(sub, os.path.basename(p)))
print('bundle:', z, os.path.getsize(z), 'bytes')
from google.colab import files
files.download(z)
"""))
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(R, "colab", "camelyon17_d4s_colab.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("written", out, len(cells), "cells")
