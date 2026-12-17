# Start a fresh cups_pool recording every time.
# Any existing cups_pool is moved to a timestamped backup folder (not deleted),
# so an accidental run never destroys demos.
#
# Usage (in the lerobot conda env):  .\record_fresh.ps1
#        or with a different count:   .\record_fresh.ps1 -Episodes 10
#
# Videos are encoded in batches of -EncodeEvery demos instead of after every
# demo, so there's one longer pause per batch instead of ~25 s after each demo.
# Remaining demos are always encoded when the session ends (Esc or Ctrl+C too).

param([int]$Episodes = 30, [int]$EncodeEvery = 10)

$repo = "YOUR_HF_USER/cups_pool"
$root = Join-Path $env:USERPROFILE ".cache\huggingface\lerobot"
$dataset = Join-Path $root ($repo -replace "/", "\")

if (Test-Path $dataset) {
    $backup = "$dataset" + "_old_" + (Get-Date -Format "yyyyMMdd_HHmmss")
    Move-Item $dataset $backup
    Write-Host "Moved previous recording to $backup"
}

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
    --side_schedule="$PSScriptRoot\schedule.csv"
