# Builds the three image stages in order; each stage is tagged, so a failed or interrupted build resumes
# from the last finished stage instead of starting over.  Usage: .\build.ps1 [-Force]
param([switch]$Force)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$stages = @(
  @{ Tag = "avatar-poc:deps";       File = "docker/Dockerfile.deps" },
  @{ Tag = "avatar-poc:tools";      File = "docker/Dockerfile.tools" },
  @{ Tag = "avatar-poc:musetalk15"; File = "Dockerfile" }
)
foreach ($s in $stages) {
  $exists = docker images -q $s.Tag
  if ($exists -and -not $Force -and $s.Tag -ne "avatar-poc:musetalk15") { Write-Host "== $($s.Tag) already built, skipping"; continue }
  Write-Host "== Building $($s.Tag)"
  docker build -f $s.File -t $s.Tag .
  if ($LASTEXITCODE -ne 0) { throw "Build of $($s.Tag) failed" }
}
