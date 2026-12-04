<#
.SYNOPSIS
  Runs the talking-avatar pipeline in Docker on Windows (Docker Desktop + WSL2, NVIDIA GPU).
.EXAMPLE
  .\run.ps1 -Video data\avatar_raw.mp4 -Audio data\speech_raw.wav
#>
param(
  [Parameter(Mandatory)] [string]$Video,
  [Parameter(Mandatory)] [string]$Audio,
  [string]$OutName = "out",
  [int]$Batch = 8,          # 8 for 8 GB GPUs, 20+ for 24 GB
  [int]$SrSeq = 15,         # RealBasicVSR window: 15 for 8 GB GPUs, 30 for 24 GB
  [int]$Res = 1080,
  [int]$Enhance = 1,
  [string]$Encoder = "libx264",
  [string]$Image = "avatar-poc:musetalk15"
)
$ErrorActionPreference = "Stop"
$data = Join-Path $PSScriptRoot "data"
New-Item -ItemType Directory -Force $data | Out-Null

function Copy-IntoData([string]$path) {
  $full = (Resolve-Path $path).Path
  if ((Split-Path $full -Parent) -ne $data) { Copy-Item $full $data -Force }
  return Split-Path $full -Leaf
}
$v = Copy-IntoData $Video
$a = Copy-IntoData $Audio

# The repo's own pipeline scripts are mounted over the copies baked into the image, so script changes take
# effect without rebuilding the (40 GB) image.
$mounts = foreach ($f in "run_poc.sh", "enhance_face.py", "sr_crops.py", "measure_stability.py") {
  "-v"; "$(Join-Path $PSScriptRoot $f):/opt/poc/${f}:ro"
}
docker run --rm --gpus all --shm-size=4g `
  -e BATCH=$Batch -e SR_SEQ=$SrSeq -e RES=$Res -e ENHANCE=$Enhance -e ENCODER=$Encoder `
  -v "${data}:/data" @mounts $Image `
  bash /opt/poc/run_poc.sh "/data/$v" "/data/$a" "/data/$OutName"
if ($LASTEXITCODE -ne 0) { throw "Pipeline failed (exit $LASTEXITCODE)" }
Write-Host "Outputs in $data\$OutName"
