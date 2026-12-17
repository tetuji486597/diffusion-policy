You are running the robot test phase of my CS2470 research experiment, hands-free. I am not at the keyboard. An SO-101 robot arm runs trained policies (ACT and Diffusion, 3 data splits each) and we record which cup it reaches for. Everything is already set up and validated; your job is to run the schedule exactly, check every block, and keep a record. Do NOT change any code, settings or files other than the logs/notes described below.

## Setup (do once)
- Working directory: `C:\Users\gordo\Desktop\lerobot\experiment`
- Check the conda env: `python -c "import torch, lerobot; print('ok')"`. If that fails, use `C:\Users\gordo\miniconda3\envs\lerobot\python.exe` for every python call and prepend `C:\Users\gordo\miniconda3\envs\lerobot;C:\Users\gordo\miniconda3\envs\lerobot\Scripts` to PATH when you launch eval_block.ps1 (it calls `python`).
- Read `eval_schedule.csv`: 18 blocks (3 rounds x 6), columns round,block,model,split,episodes. Run them strictly in file order.
- Telegram: run `python notify.py "Autorun starting"`. If it fails, tell me in your reply and stop (I need the messages because I'm away). Otherwise start `python cup_watch.py` IN THE BACKGROUND and leave it running for the whole session. It texts me itself if a cup is knocked over or off its mark at the start of a run, and logs every check to `cup_watch.jsonl`. If it exits, restart it once and note that in the journal.
- For each row, compute `expected` = the sum of `episodes` over all rows so far (including this one) with the same model AND split. Example: dp 80_20 is 17 after round 1, 34 after round 2, 50 after round 3.

## For each block, in order
1. Read `C:\Users\gordo\.cache\huggingface\lerobot\YOUR_HF_USER\eval_<model>_<split>\meta\info.json` -> `total_episodes` (0 if the folder doesn't exist).
   - If total >= expected: this block is already done (e.g. after a restart). Run the check (step 3) and move on.
   - Otherwise `n = expected - total` (normally the block's `episodes`; smaller if a previous attempt stopped part-way).
2. Start the block IN THE BACKGROUND (it takes 7-30 minutes, longer than a foreground command may run):
   `powershell -ExecutionPolicy Bypass -File .\eval_block.ps1 -Model <model> -Split <split> -Episodes <n>`
   Pass no other flags. Then wait for the background task to finish. Don't poll it every few seconds, and don't run anything CPU-heavy while it runs (it slows the Diffusion policy).
   Rough durations: ACT ~25 s/rollout, Diffusion ~45 s/rollout, plus ~4 s/rollout of video encoding at the end.
3. Check it: `python check_block.py <model> <split> <expected>`. It prints PASS or STOP and appends its numbers to `block_checks.jsonl`.
   - PASS: append a journal entry (below) and go on to the next block.
   - STOP because the block crashed or holds fewer rollouts than expected: look at the newest `logs\eval_<model>_<split>_*.log`, then retry ONCE from step 1 (it resumes and only adds the missing rollouts). If it fails again, stop everything (see "Stopping").
   - STOP for anything else (a cup off its mark, a wrong start pose, wrong settings, a missing or short video): stop everything. These need a human; don't retry, don't try to fix them.
4. After the last block of each round (blocks 6, 12 and 18): run `python score_rollouts.py` and save its full output to `results\round_<N>_scores.txt`, and copy `eval_results.csv` (score_rollouts.py writes it in the experiment folder) to `results\round_<N>_eval_results.csv`.

## Journal
Keep `run_journal.md` in the experiment folder. One entry per block: round/block, model, split, episodes run, start and end time, the check_block.py output (copy it verbatim), and anything unusual from the log (warnings, slow plans, retries). This goes into my research report, so be factual and complete.

## Rules
- Never edit, rename, move or delete anything in `models\`, the datasets under `.cache\huggingface\lerobot\YOUR_HF_USER\`, or any script. Never run `lerobot.teleoperate` or a second `eval_block.ps1` while one is running.
- Never use `--force`-style shortcuts, never change -MaxSteps/-ResetTime/-ReadyPose/-DiffusionSteps/-MaxMove, never re-record or remove rollouts, even ones that look bad. Bad-looking rollouts are data.
- If something isn't covered here, stop and write it up instead of improvising.

## Stopping
If you stop early: write in `run_journal.md` exactly where you stopped (round/block, model, split, rollouts done vs expected), the check_block.py output and the relevant log lines, and what you think a human needs to do. Send me one Telegram line with `python notify.py "<message>"` saying it stopped, where, and why (e.g. "Autorun STOPPED at round 2 block 3 (act 80_20, 25/34): right cup off its mark in runs 27-29. Fix the cup, then tell Claude to continue."). Leave cup_watch.py running. Then end your turn. When I come back and say continue, rerun check_block.py for that block and carry on from step 1 for the same block. A cup that was off its mark is already recorded and I'll deal with it in the analysis, so a cup-only STOP on a block I've reviewed doesn't need to stop you again.

## When all 18 blocks pass
Run `python score_rollouts.py` one last time and save it as `results\final_scores.txt` (plus the CSV and any plot it writes). Finish the journal with a short summary: total time, rollouts per model, any retries, and the final table. Send `python notify.py "Testing finished: all 400 rollouts recorded and checked."`, stop the cup_watch.py background task, then end your turn.

Start now with the setup check, then round 1 block 1.

