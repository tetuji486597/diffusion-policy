# Add more demos to the existing cups_pool (same settings as record_fresh.ps1).
# Episode numbers carry on from where the last session stopped.
#
# Usage (in the lerobot conda env):  .\record_continue.ps1
#        or with a different count:   .\record_continue.ps1 -Episodes 50

param([int]$Episodes = 30, [int]$EncodeEvery = 10)

$repo = "YOUR_HF_USER/cups_pool"
$dataset = Join-Path $env:USERPROFILE (".cache\huggingface\lerobot\" + ($repo -replace "/", "\"))
$info = Join-Path $dataset "meta\info.json"

if (-not (Test-Path $info)) {
    Write-Host "No recording to continue at $dataset. Use .\record_fresh.ps1 instead."
    exit 1
}
$done = (Get-Content $info -Raw | ConvertFrom-Json).total_episodes
if ($done -eq 0) {
    Write-Host "The existing recording has 0 demos, so it can't be resumed. Use .\record_fresh.ps1 instead."
    exit 1
}
Write-Host "Continuing from episode $done (adding $Episodes demos)"

python -m lerobot.record `
    --robot.type=so101_follower `
    --robot.port=COM24 `
    --robot.id=my_awesome_follower_arm `
    --robot.cameras="{ fixed: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, rotation: 180}, handeye: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" `
    --teleop.type=so101_leader `
    --teleop.port=COM22 `
    --teleop.id=my_awesome_leader_arm `
    --display_data=true `
    --dataset.repo_id=$repo `
    --dataset.single_task="Grab a cup" `
    --dataset.num_episodes=$Episodes `
    --dataset.episode_time_s=10 `
    --dataset.reset_time_s=10 `
    --dataset.push_to_hub=false `
    --dataset.video_encoding_batch_size=$EncodeEvery `
    --side_schedule="$PSScriptRoot\schedule.csv" `
    --resume=true
