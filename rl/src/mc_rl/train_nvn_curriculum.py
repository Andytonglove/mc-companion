"""Run the gated NvN curriculum with the existing PPO trainer.

Promotion rule: a stage advances only when eval wins/episodes >= gate.
On failure the stage is retried with doubled PPO steps; after max_retries the
run stops (BLOCKED) instead of silently moving to a harder stage.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
from mc_rl.curriculum import DEFAULT_1V2_STAGES, FROM_SCRATCH_STAGES, SUITES, Stage, should_promote, stage_table


def run_stage(stage: Stage, init: str, out_dir: Path, steps: int, episodes: int) -> dict:
    out = out_dir / stage.name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", "-m", "mc_rl.train_entity_pointer_ppo", *stage.ppo_args(init, str(out), steps, episodes)]
    print("RUN", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True)
    result = json.loads((out / "eval.json").read_text())
    return {"stage": stage.name, "wins": result["wins"], "episodes": result["episodes"],
            "gate": stage.min_win_rate, "passed": should_promote(result["wins"], result["episodes"], stage.min_win_rate)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="", help="starting checkpoint; empty = from scratch")
    p.add_argument("--out", required=True)
    p.add_argument("--suite", choices=sorted(SUITES), default="default")
    p.add_argument("--stages", default="")
    p.add_argument("--steps-override", type=int, default=0)
    p.add_argument("--episodes-override", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    suite = SUITES[a.suite]
    wanted = set(a.stages.split(",")) if a.stages else {s.name for s in suite}
    stages = [s for s in suite if s.name in wanted]
    if a.dry_run:
        print(stage_table(stages)); return 0
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    init = a.init
    history = []
    for stage in stages:
        passed = False
        for attempt in range(stage.max_retries + 1):
            steps = (a.steps_override or stage.steps) * (2 ** attempt)
            episodes = a.episodes_override or stage.eval_episodes
            result = run_stage(stage, init, out_dir / f"attempt{attempt}", steps, episodes)
            history.append(result)
            print(json.dumps(result), flush=True)
            if result["passed"]:
                passed = True
                init = str((out_dir / f"attempt{attempt}" / stage.name / "policy.pt").resolve())
                break
        if not passed:
            (out_dir / "curriculum_state.json").write_text(json.dumps({"status": "BLOCKED", "stage": stage.name, "history": history}, indent=2))
            print(f"BLOCKED at {stage.name}", flush=True); return 2
    (out_dir / "curriculum_state.json").write_text(json.dumps({"status": "COMPLETED", "history": history}, indent=2))
    print("COMPLETED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
