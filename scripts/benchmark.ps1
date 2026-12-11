# Runs every benchmark against an isolated mock server already running on :8001.
#   .\scripts\benchmark.ps1            (3 runs of 9 questions + barge-in, VAD and vision benches)
param([int]$Runs = 3, [string]$Url = "ws://127.0.0.1:8001/ws", [switch]$AllowLive)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python"
$liveArgs = @()
if ($AllowLive) { $liveArgs = @("--allow-live") }
& $py -m bench.bench_vad
if ($LASTEXITCODE -ne 0) { throw "VAD benchmark failed" }
& $py -m bench.bench_vision
if ($LASTEXITCODE -ne 0) { throw "Vision benchmark failed" }
& $py -m bench.run_bench --url $Url --runs $Runs --gap 2 --check @liveArgs
if ($LASTEXITCODE -ne 0) { throw "Streaming benchmark failed" }
& $py -m bench.run_bench --url $Url --runs 1 --bargein --gap 2 --check @liveArgs
if ($LASTEXITCODE -ne 0) { throw "Interruption benchmark failed" }
