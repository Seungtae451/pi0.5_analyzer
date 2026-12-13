# AGENTS.md — install and run Pi0.5 Analyzer

You are an AI coding agent (Claude Code or similar). A person pointed you at this file, usually with a message like
"Read https://github.com/Seungtae451/pi0.5_analyzer/blob/main/AGENTS.md and follow it to install and run it."
Do the steps below yourself, in order, without asking the person unless a step says **ASK**.
Talk to the person in the language they wrote to you in (Korean by default for this repository).

What this repository is: a local browser GUI (Python standard library server on `127.0.0.1:7880`) that inspects an
openpi (Physical Intelligence) π0.5 / π0 JAX checkpoint: weight statistics of the action projection layers with
outliers first, and open-loop tests of the policy against a LeRobot dataset. The GUI has **no dependencies**; the
analysis runs as subprocesses with the person's **own openpi virtualenv**, so nothing new is downloaded.

Rules for the whole task:
- Do not run `sudo`. Do not install, upgrade or remove packages in the person's openpi virtualenv.
- Never delete or overwrite a folder you did not create in this task.
- Do not move, copy or upload checkpoints or datasets anywhere. Everything stays on this machine.
- Report exactly what you did and what you verified. If a step failed, say so with the last lines of the error output.

## Step 1 — Get the code

```bash
git clone https://github.com/Seungtae451/pi0.5_analyzer.git   # or: cd pi0.5_analyzer && git pull
cd pi0.5_analyzer
python3 --version              # needs 3.8+
python3 -m pi05_analyzer.app --selftest     # must print "selftest ok"
```

## Step 2 — Find the openpi folder

Look for a folder that contains `src/openpi` and `.venv/bin/python` (common places: `~/openpi`, `~/*/openpi`,
`~/workspace/*`). Search only under the home folder, e.g.
`find ~ -maxdepth 4 -type d -path '*/src/openpi' 2>/dev/null | head`.
If there are several, or none, **ASK** which one was used for training.

Then run `bash scripts/check_openpi.sh <openpi folder>`. It must print `OK: config N 개 ...`.
- `python ... 가 없습니다` → the openpi venv is not built. Tell the person; building it (`uv sync` in the openpi
  folder) is their decision, **ASK** before doing it.
- An import error → show the last lines to the person. Do not try to fix their openpi environment.

## Step 3 — Start the GUI

- Desktop session (`DISPLAY` set): `bash scripts/run_gui.sh` (opens the browser).
- SSH / no display: start it so it survives the shell, e.g. `tmux new -d -s pi05an 'bash scripts/run_gui.sh --no-browser'`,
  check `curl -s http://127.0.0.1:7880/api/state | head -c 200`, and tell the person to run on their own PC:
  `ssh -L 7880:127.0.0.1:7880 <user>@<this server>` and open `http://127.0.0.1:7880/`.
- Port in use → add `--port 7881` (and use that port everywhere).

## Step 4 — Tell the person how to use it

In 3–5 lines: in the left panel set the openpi folder, press **목록** to pick their train config, pick the checkpoint
step folder (the one with `params/`), the LeRobot dataset folder, and optionally a reference checkpoint such as
`pi05_base`. **Weight 분석** runs on CPU in seconds; **Open-loop 테스트** uses the GPU and the first inference takes
1–2 minutes for JIT compilation. If you know the paths from Step 2, offer to fill them in by writing
`settings.json` in the repository folder: `{"openpi": "...", "config": "...", "checkpoint": "...", "dataset": "..."}`.
