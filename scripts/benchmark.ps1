# Runs every benchmark against a server that is already running on :8000.
#   .\scripts\benchmark.ps1            (3 runs of 9 questions + barge-in, VAD and vision benches)
param([int]$Runs = 3)
$py = ".\.venv\Scripts\python"
& $py -m bench.bench_vad
& $py -m bench.bench_vision
& $py -m bench.run_bench --runs $Runs --gap 2
& $py -m bench.run_bench --runs 1 --bargein --gap 2
