#!/usr/bin/env bash
# Set up the machine that runs the section 3 alignment cells (WhisperX + Montreal Forced Aligner):
# python venv, the ESD dataset (unzipped from "Emotional Speech Dataset (ESD).zip"), micromamba and the MFA env.
# No sudo needed. Safe to re-run: the install steps skip what is already there, and the dataset is re-extracted every
# time (delete data/ first if you want to be sure nothing old is left over).
#
#   bash setup_align_machine.sh
#   source .venv-align/bin/activate && jupyter lab        # or run the notebook however you like
#
# Afterwards, `mfa` is on the venv's PATH (a small wrapper around the conda env), so the notebook's
# run_mfa() works from the same kernel as run_whisperx().
set -euo pipefail

cd "$(dirname "$0")"                       # the 542/ folder
VENV=.venv-align
MAMBA_ROOT="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
MAMBA_BIN="$HOME/.local/bin/micromamba"

echo "== python venv ($VENV)"
command -v python3 >/dev/null || { echo "python3 not found"; exit 1; }
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install -r requirements.txt -r requirements-align.txt

echo "== ESD dataset"
# Looks for the zip in this folder, then the folder above; or pass the path: ESD_ZIP=/some/where.zip bash setup_align_machine.sh
ZIP="${ESD_ZIP:-}"
if [ -z "$ZIP" ]; then
    for cand in "Emotional Speech Dataset (ESD).zip" "../Emotional Speech Dataset (ESD).zip"; do
        [ -f "$cand" ] && { ZIP="$cand"; break; }
    done
fi
[ -f "$ZIP" ] || { echo "can't find 'Emotional Speech Dataset (ESD).zip' in $(pwd) or its parent (or set ESD_ZIP=/path/to/it.zip)"; exit 1; }
echo "extracting $ZIP -> data/Emotion Speech Dataset/  (always overwrites, so a re-run rebuilds everything)"
"$VENV/bin/python" - "$ZIP" data <<'PY'
import os, re, shutil, sys, zipfile
from pathlib import Path

zip_path, dest = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
PREFIX = 'Emotion Speech Dataset/'
z = zipfile.ZipFile(zip_path)
# the zip has a parallel __MACOSX/ tree of ._ resource-fork files plus .DS_Store files: leave those behind
# only the English speakers (0011-0020) are used; ESD_ALL=1 also extracts the Mandarin speakers 0001-0010
wanted = re.compile(PREFIX + r'(\d{4})/') if os.environ.get('ESD_ALL') else re.compile(PREFIX + r'(001[1-9]|0020)/')
members = [m for m in z.infolist() if wanted.match(m.filename) and not m.is_dir()
           and not Path(m.filename).name.startswith('._') and Path(m.filename).name != '.DS_Store']
print(f'{len(members)} files to extract')
for n, m in enumerate(members, 1):
    target = (dest / m.filename).resolve()
    if dest not in target.parents:                       # never write outside data/
        sys.exit(f'refusing suspicious path in zip: {m.filename}')
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')       # write then rename: an interrupted run leaves no half-written .wav
    with z.open(m) as src, open(part, 'wb') as out:      # zipfile verifies each file's CRC as it reads, so a damaged zip fails loudly here
        shutil.copyfileobj(src, out)
    part.replace(target)
    if n % 5000 == 0:
        print(f'  {n}/{len(members)}', flush=True)

root = dest / 'Emotion Speech Dataset'
problems = []
for spk in range(11, 21):                                # the English speakers the notebook uses
    d = root / f'{spk:04d}'
    n_wav = len(list(d.glob('*/*.wav')))
    if n_wav != 1750 or not (d / f'{spk:04d}.txt').exists():
        problems.append(f'{d.name}: {n_wav} wavs, transcript {"present" if (d / f"{spk:04d}.txt").exists() else "MISSING"}')
if problems:
    sys.exit('incomplete after extraction:\n  ' + '\n  '.join(problems))
print('speakers 0011-0020: 1750 wavs + transcript each')
PY

echo "== can every English-speaker wav be opened here? (check_esd.py exits non-zero, and this script stops, if not)"
"$VENV/bin/python" check_esd.py --speakers $(seq -f '%04g' 11 20)

echo "== micromamba"
if [ ! -x "$MAMBA_BIN" ] && ! command -v micromamba >/dev/null; then
    command -v bzip2 >/dev/null || { echo "bzip2 is needed to unpack micromamba (ask for it to be installed, or put the binary at $MAMBA_BIN yourself)"; exit 1; }
    case "$(uname -m)" in
        x86_64)        PLATFORM=linux-64 ;;
        aarch64|arm64) PLATFORM=linux-aarch64 ;;
        *) echo "unsupported architecture: $(uname -m)"; exit 1 ;;
    esac
    mkdir -p "$HOME/.local/bin"
    curl -Ls "https://micro.mamba.pm/api/micromamba/$PLATFORM/latest" | tar -xj -C "$HOME/.local" bin/micromamba
fi
MM="$(command -v micromamba || echo "$MAMBA_BIN")"
export MAMBA_ROOT_PREFIX="$MAMBA_ROOT"

echo "== MFA conda env"
if [ ! -d "$MAMBA_ROOT/envs/mfa" ]; then
    "$MM" create -y -n mfa -c conda-forge montreal-forced-aligner
fi
"$MM" run -n mfa mfa model download acoustic   english_us_arpa
"$MM" run -n mfa mfa model download dictionary english_us_arpa

echo "== make 'mfa' callable from the venv"
cat > "$VENV/bin/mfa" <<EOF
#!/usr/bin/env bash
export MAMBA_ROOT_PREFIX="$MAMBA_ROOT"
exec "$MM" run -n mfa mfa "\$@"
EOF
chmod +x "$VENV/bin/mfa"

echo "== checks"
"$VENV/bin/python" - <<'PY'
import torch, whisperx, praatio
print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())
PY
"$VENV/bin/mfa" version

cat <<MSG

Done. Next:  source $VENV/bin/activate
MSG
