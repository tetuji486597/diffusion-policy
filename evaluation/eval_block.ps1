# Run one block of robot test rollouts for one trained model.
# The policy drives the follower; the leader arm only matters during resets, so leave
# it resting at the home pose and the follower snaps back home after every rollout.
#
# Usage (in the lerobot conda env):
#   .\eval_block.ps1 -Model act -Split 80_20 -Episodes 17   # added to eval_act_80_20
#   .\eval_block.ps1 -Model dp -Split 95_5 -Pilot -Episodes 5   # throwaway pilot run
#
# Models are expected at experiment\models\<model>_<split>\ (the contents of Oscar's
# ~/runs/<model>_<split>/checkpoints/last/pretrained_model).

param(
    [Parameter(Mandatory)][ValidateSet("act", "dp")][string]$Model,
    [Parameter(Mandatory)][ValidateSet("50_50", "80_20", "95_5")][string]$Split,
    [int]$Episodes = 20,
    [switch]$Pilot,
    # Diffusion only: fewer denoising steps with DDIM so the laptop CPU keeps up.
    # Decide this in the pilot, then keep it fixed for every diffusion rollout.
    [int]$DiffusionSteps = 10,
    # Joint pose each rollout starts from (pan, lift, elbow, wrist flex, wrist roll, gripper).
    # The demos sat still at home for ~6.5 s before moving, so a policy started at home mostly
    # waits. Target = halfway between the left and right demos' median pose once the shoulder had
    # lifted ~10 deg (pan at home), so the start favours neither side: -0.4,-85.7,75.0,23.6,-0.2,0.8.
    # The servos settle a few degrees off what they're told (elbow +3.9, wrist +1.3, measured in the
    # first pilot), so the command below is the target minus that offset. Keep it fixed for all runs.
    [string]$ReadyPose = "-0.4,-85.1,71.0,22.4,-0.5,0.9",
    # Every rollout ends after exactly this many moves (= 6 s of demo at 20 Hz), however long
    # the policy spends thinking. score_rollouts.py scores the same 120 moves (its MAX_FRAMES).
    # Cut from 200 after the v2 pilots: sides were chosen by move 5-13 (ACT) and 9-68 (Diffusion);
    # the rest was just hovering.
    [int]$MaxSteps = 120,
    # Optional speed limit (lerobot's --robot.max_relative_target, degrees per move). OFF (0): tried 5
    # in the v2 ACT pilot and it backfired. The servo pushes in proportion to how far its target is,
    # so capping that gap also caps the force, and the shoulder/elbow could no longer lift the arm's
    # weight: the start pose came out ~14 deg off and most runs barely moved. Cup knocking wasn't
    # caused by speed anyway (the demos' hover sits right at the cup rim).
    [int]$MaxMove = 0,
    # Pause between rollouts. With a start pose the arm lifts away and waits there (record.py), so
    # this is only time to straighten a cup (the cups are taped down).
    [int]$ResetTime = 2
)

# Only one program can hold the arms and cameras; a second one also corrupts the dataset.
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*lerobot.record*" -or $_.CommandLine -like "*lerobot.teleoperate*" }
if ($running) {
    Write-Host "Another lerobot record/teleoperate is still running (PID $($running.ProcessId -join ', ')). Close it first."
    exit 1
}

$policy = Join-Path $PSScriptRoot "models\$($Model)_$Split"
if (-not (Test-Path (Join-Path $policy "config.json"))) {
    Write-Host "No trained model at $policy (expected config.json + model.safetensors)."
    exit 1
}

$name = if ($Pilot) { "eval_pilot_$($Model)_$Split" } else { "eval_$($Model)_$Split" }
$repo = "YOUR_HF_USER/$name"
$dataset = Join-Path $env:USERPROFILE (".cache\huggingface\lerobot\" + ($repo -replace "/", "\"))

# Continue an existing results dataset; start fresh if there is none (or it has 0 rollouts).
$resume = $false
$info = Join-Path $dataset "meta\info.json"
if (Test-Path $info) {
    $done = (Get-Content $info -Raw | ConvertFrom-Json).total_episodes
    if ($done -gt 0) {
        $resume = $true
        Write-Host "$name already has $done rollouts; adding $Episodes"
    } else {
        Remove-Item $dataset -Recurse -Force
    }
}
if (-not $resume) { Write-Host "Starting $name with $Episodes rollouts" }

$extra = @()
if ($Model -eq "dp" -and $DiffusionSteps -gt 0) {
    $extra += "--policy.noise_scheduler_type=DDIM", "--policy.num_inference_steps=$DiffusionSteps"
}
if ($resume) { $extra += "--resume=true" }
if ($ReadyPose) { $extra += "--start_pose=[$ReadyPose]" }

# Rollouts end after $MaxSteps moves. Diffusion pauses ~0.85 s on the laptop CPU every 8 moves,
# so its 200 moves take ~30-60 s (CPU load dependent) instead of ~11 s; these limits are only a
# safety stop and should never be what ends a run.
$episodeTime = if ($Model -eq "dp") { 120 } else { 20 }
$extra += "--max_steps=$MaxSteps"
if ($MaxMove -gt 0) { $extra += "--robot.max_relative_target=$MaxMove" }

# Everything printed during the block is also saved to experiment\logs\<dataset>_<time>.log.
# (Per-step timing and every planned action chunk go to the dataset's meta\rollout_log.jsonl.)
$logDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("{0}_{1}.log" -f $name, (Get-Date -Format "yyyyMMdd_HHmmss"))
"eval_block.ps1 -Model $Model -Split $Split -Episodes $Episodes -Pilot:$Pilot -DiffusionSteps $DiffusionSteps -ReadyPose $ReadyPose -MaxSteps $MaxSteps -MaxMove $MaxMove -ResetTime $ResetTime models=$policy" | Add-Content -Path $log -Encoding utf8
$env:PYTHONUNBUFFERED = "1"

# fps=20: the demos were actually recorded at ~20 steps/s, so this replays them at demo speed.
python -m lerobot.record `
    --robot.type=so101_follower `
    --robot.port=COM24 `
    --robot.id=my_awesome_follower_arm `
    --robot.cameras="{ fixed: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, rotation: 180}, handeye: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}" `
    --teleop.type=so101_leader `
    --teleop.port=COM22 `
    --teleop.id=my_awesome_leader_arm `
    --policy.path=$policy `
    --display_data=false `
    --dataset.repo_id=$repo `
    --dataset.single_task="Grab a cup" `
    --dataset.fps=20 `
    --dataset.num_episodes=$Episodes `
    --dataset.episode_time_s=$episodeTime `
    --dataset.reset_time_s=$ResetTime `
    --dataset.push_to_hub=false `
    --dataset.video_encoding_batch_size=$Episodes `
    @extra *>&1 | ForEach-Object { $line = "$_"; Write-Host $line; Add-Content -Path $log -Value $line -Encoding utf8 }
Write-Host "Console log saved to $log"
