# Shared paths for the launchers. Source this file; do not run it.
#
#   PRIME_RL_ROOT   prime-rl checkout with its own .venv   (default: ../prime-rl)
#   HF_HOME         Hugging Face cache                     (default: ~/.cache/huggingface)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PRIME_RL_ROOT="${PRIME_RL_ROOT:-$(dirname "$REPO")/prime-rl}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
PY="$REPO/.venv/bin/python"
cd "$REPO"
mkdir -p runs

if [ -f .env ]; then set -a; . ./.env; set +a; fi

say(){ echo "[$(basename "$0" .sh)] $(date '+%F %T') $*"; }
fail(){ say "FATAL $*" >&2; exit 1; }

# First `key = "value"` / `key = number` in a TOML file.
toml(){ grep -m1 "^$2 = " "$1" | sed -E 's/^[^=]*= *//; s/ *#.*//; s/^"//; s/"$//'; }
abspath(){ case "$1" in /*) echo "$1" ;; *) echo "$REPO/$1" ;; esac; }

# prime-rl runs from its own directory, so hand it a copy of the config with the
# repository-relative paths made absolute.
resolve_config(){   # <config> <destination>
  sed -E "s#\"(runs|datasets)/#\"$REPO/\1/#g" "$1" > "$2"
}

# vLLM needs image/video processor configs for Qwen3.5 even when serving text,
# and the trainer does not write them.
copy_processor_configs(){   # <base model id> <weights root>
  "$PY" - "$1" "$2" <<'PYEOF'
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
    src = hf_hub_download(sys.argv[1], name)
    for step in Path(sys.argv[2]).glob("step_*"):
        if not (step / name).exists():
            shutil.copy(src, step / name)
PYEOF
}
