# usage: watch_kaggle.sh <owner/slug> [seconds to stream]  -> key lines of the live log
# (plain `kaggle kernels logs` returns nothing while a run is live; -f streams it from the start)
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
timeout ${2:-90} kaggle kernels logs -f "$1" 2>&1 | grep -E "TEACHER|PPL|plan:|LittleBit layers|step |EVAL|checkpoint|RESUMED|SESSION|Traceback|Error|error" | cut -c1-500
