#!/usr/bin/env python3
"""Run the full rock_pilot scene pipeline unattended for one photo."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


CUTOUT_COST_USD = 0.14
RAW_COST_USD = 1.40


def resolve_scene_dir(scene_arg: str, root_dir: Path) -> tuple[Path, str]:
    """Resolve the scene directory and return (abs_path, arg_for_subprocesses)."""
    p = Path(scene_arg)
    if p.is_absolute():
        abs_dir = p.resolve()
    elif (Path.cwd() / p).exists():
        abs_dir = (Path.cwd() / p).resolve()
    else:
        abs_dir = (root_dir / p).resolve()

    try:
        rel = abs_dir.relative_to(root_dir)
        return abs_dir, rel.as_posix()
    except ValueError:
        return abs_dir, str(abs_dir)


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    if not env.get("OPENROUTER_API_KEY"):
        env["OPENROUTER_API_KEY"] = "sk-or-v1-proxy"
    return env


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], prefix: str) -> int:
    """Run a subprocess, streaming combined stdout/stderr with a stage prefix."""
    print(f"[{prefix}] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{prefix}] {line}", end="", flush=True)
    return proc.wait()


def is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return True
    except (OSError, json.JSONDecodeError):
        return False


def has_non_empty_list(path: Path, key: str) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    val = data.get(key)
    return isinstance(val, list) and len(val) > 0


def list_trajectory_files(traj_dir: Path) -> set[Path]:
    if not traj_dir.is_dir():
        return set()
    return set(traj_dir.glob("turn_*.json"))


def read_neon_usage(before: set[Path], traj_dir: Path) -> tuple[float, int, int]:
    """Sum cost, prompt_tokens, completion_tokens from newly created trajectory files."""
    after = list_trajectory_files(traj_dir)
    new_files = sorted(after - before)
    cost = 0.0
    tokens_in = 0
    tokens_out = 0
    for f in new_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        usage = data.get("usage")
        if isinstance(usage, dict):
            try:
                cost += float(usage.get("cost") or 0.0)
            except (TypeError, ValueError):
                pass
            try:
                tokens_in += int(usage.get("prompt_tokens") or 0)
            except (TypeError, ValueError):
                pass
            try:
                tokens_out += int(usage.get("completion_tokens") or 0)
            except (TypeError, ValueError):
                pass
    return cost, tokens_in, tokens_out


def list_files(folder: Path) -> set[Path]:
    if not folder.is_dir():
        return set()
    return {p for p in folder.iterdir() if p.is_file()}


def _find_cost_in_dict(d: dict[str, Any]) -> float | None:
    preferred = ("total_cost", "cost", "total_cost_usd", "cost_usd")
    for k in preferred:
        if k in d and isinstance(d[k], (int, float)):
            return float(d[k])
    for k, v in d.items():
        if "cost" in str(k).lower() and isinstance(v, (int, float)):
            return float(v)
    return None


def extract_pieces_cost(pieces_run_path: Path) -> float | None:
    if not pieces_run_path.is_file():
        return None
    try:
        data = json.loads(pieces_run_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    totals = data.get("totals")
    if isinstance(totals, dict):
        c = _find_cost_in_dict(totals)
        if c is not None:
            return c
    return _find_cost_in_dict(data)


def run_neon_stage(
    stage_name: str,
    piece_name: str,
    instruction_rel: str,
    scene_rel: str,
    images: list[str],
    labels: list[str],
    root_dir: Path,
    traj_dir: Path,
    env: dict[str, str],
) -> tuple[int, float, float, int, int]:
    """Run harness/neon.py and return (returncode, seconds, cost, tokens_in, tokens_out)."""
    cmd = [
        "python3",
        "harness/neon.py",
        "--model",
        "google/gemini-4-neon",
        "--file",
        f"{scene_rel}/scene.json",
        "--instruction",
        instruction_rel,
        "--context",
        "recipe/SPEC.md",
        "recipe/polyhaven_trees.txt",
        "--images",
        *images,
        "--image-labels",
        *labels,
        "--stage",
        "auto",
        "--piece",
        piece_name,
        "--reasoning",
        "medium",
        "--max-tokens",
        "40000",
    ]
    before = list_trajectory_files(traj_dir)
    t0 = time.time()
    rc = run_cmd(cmd, cwd=root_dir, env=env, prefix=stage_name)
    dt = time.time() - t0
    cost, tin, tout = read_neon_usage(before, traj_dir)
    return rc, dt, cost, tin, tout


def run_pieces_stage(
    stage_name: str,
    scene_dir: Path,
    scene_rel: str,
    root_dir: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    if not has_non_empty_list(scene_dir / "scene.json", "generate"):
        print(f"[{stage_name}] skipped (empty generate)", flush=True)
        return {
            "stage": stage_name,
            "seconds": 0.0,
            "cost": 0.0,
            "tokens_in": 0,
            "tokens_out": 0,
            "ok": True,
            "note": "skipped (empty generate)",
            "_kind": "pieces",
        }

    cutouts_dir = scene_dir / "cutouts"
    raw_dir = scene_dir / "raw"
    pieces_run_path = scene_dir / "out" / "pieces_run.json"

    cutouts_before = list_files(cutouts_dir)
    raw_before = list_files(raw_dir)
    prev_mtime = pieces_run_path.stat().st_mtime if pieces_run_path.is_file() else None

    t0 = time.time()
    rc = run_cmd(
        ["python3", "recipe/pieces.py", scene_rel],
        cwd=root_dir,
        env=env,
        prefix=stage_name,
    )
    dt = time.time() - t0

    cost: float | None = None
    if pieces_run_path.is_file():
        new_mtime = pieces_run_path.stat().st_mtime
        if prev_mtime is None or new_mtime != prev_mtime:
            cost = extract_pieces_cost(pieces_run_path)

    if cost is None:
        new_cutouts = len(list_files(cutouts_dir) - cutouts_before)
        new_raw = len(list_files(raw_dir) - raw_before)
        cost = new_cutouts * CUTOUT_COST_USD + new_raw * RAW_COST_USD

    ok = rc == 0
    note = ""
    if rc == 1:
        note = "some piece failed (exit 1); continued"
    elif rc != 0:
        note = f"exit {rc}"

    return {
        "stage": stage_name,
        "seconds": round(dt, 2),
        "cost": round(cost, 6),
        "tokens_in": 0,
        "tokens_out": 0,
        "ok": ok,
        "note": note,
        "_kind": "pieces",
    }


def run_library_stage(
    stage_name: str,
    scene_rel: str,
    root_dir: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    t0 = time.time()
    rc = run_cmd(
        ["python3", "recipe/library.py", scene_rel],
        cwd=root_dir,
        env=env,
        prefix=stage_name,
    )
    dt = time.time() - t0

    ok = rc == 0
    note = "" if ok else f"exit {rc}; continued"

    return {
        "stage": stage_name,
        "seconds": round(dt, 2),
        "cost": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "ok": ok,
        "note": note,
        "_kind": "library",
    }


def run_build_stage(
    stage_name: str,
    round_idx: int,
    scene_rel: str,
    root_dir: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    viewer_out = f"{scene_rel}/out/viewer.html"
    round_out = f"{scene_rel}/out/round_{round_idx}"

    t0 = time.time()
    rc1 = run_cmd(
        ["python3", "recipe/viewer.py", scene_rel, "--out", viewer_out],
        cwd=root_dir,
        env=env,
        prefix=stage_name,
    )
    rc2 = 0
    note = ""
    if rc1 == 0:
        rc2 = run_cmd(
            ["node", "recipe/shots.js", viewer_out, round_out],
            cwd=root_dir,
            env=env,
            prefix=stage_name,
        )
        if rc2 != 0:
            note = f"shots.js exit {rc2}"
    else:
        note = f"viewer.py exit {rc1}"
    dt = time.time() - t0

    return {
        "stage": stage_name,
        "seconds": round(dt, 2),
        "cost": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "ok": (rc1 == 0 and rc2 == 0),
        "note": note,
        "_kind": "build",
    }


def write_and_print_summary(stages: list[dict[str, Any]], out_dir: Path) -> None:
    total_seconds = sum(s["seconds"] for s in stages)
    neon_cost = sum(s["cost"] for s in stages if s.get("_kind") == "neon")
    pieces_cost = sum(s["cost"] for s in stages if s.get("_kind") == "pieces")
    total_cost = sum(s["cost"] for s in stages)

    clean_stages = [
        {
            "stage": s["stage"],
            "seconds": round(s["seconds"], 2),
            "cost": round(s["cost"], 6),
            "tokens_in": int(s["tokens_in"]),
            "tokens_out": int(s["tokens_out"]),
            "ok": bool(s["ok"]),
            "note": s["note"],
        }
        for s in stages
    ]

    log_data = {
        "stages": clean_stages,
        "totals": {
            "seconds": round(total_seconds, 2),
            "cost": round(total_cost, 6),
            "neon_cost": round(neon_cost, 6),
            "pieces_cost": round(pieces_cost, 6),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run_log.json"
    log_path.write_text(json.dumps(log_data, indent=2) + "\n", encoding="utf-8")

    print("\n=== Pipeline Summary ===", flush=True)
    header = (
        f"{'Stage':<14} {'Sec':>8} {'Cost ($)':>10} {'Tok In':>9} "
        f"{'Tok Out':>9} {'OK':<5} Note"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for s in clean_stages:
        print(
            f"{s['stage']:<14} {s['seconds']:>8.2f} {s['cost']:>10.4f} "
            f"{s['tokens_in']:>9d} {s['tokens_out']:>9d} "
            f"{str(s['ok']):<5} {s['note']}",
            flush=True,
        )
    print("-" * len(header), flush=True)
    print(
        f"{'TOTAL':<14} {log_data['totals']['seconds']:>8.2f} "
        f"{log_data['totals']['cost']:>10.4f} "
        f"(neon: ${log_data['totals']['neon_cost']:.4f}, "
        f"pieces: ${log_data['totals']['pieces_cost']:.4f})",
        flush=True,
    )
    print(f"Wrote {log_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the full rock_pilot pipeline unattended for one scene."
    )
    parser.add_argument("scene", help="Path to the scene folder (containing photo.png)")
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of refine rounds after build 0 (default: 3)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip the plan stage if scene.json already exists and parses",
    )
    args = parser.parse_args()

    if args.rounds < 0:
        print("Error: --rounds must be >= 0", file=sys.stderr)
        return 2

    root_dir = Path(__file__).resolve().parent.parent
    traj_dir = root_dir / "trajectory"
    scene_dir, scene_rel = resolve_scene_dir(args.scene, root_dir)

    if not (scene_dir / "photo.png").is_file():
        print(f"Error: {scene_dir / 'photo.png'} not found", file=sys.stderr)
        return 1

    out_dir = scene_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_json = scene_dir / "scene.json"
    env = make_env()
    stages: list[dict[str, Any]] = []

    # 1. plan
    if args.resume and is_valid_json(scene_json):
        print("[plan] skipped (--resume, valid scene.json exists)", flush=True)
        stages.append(
            {
                "stage": "plan",
                "seconds": 0.0,
                "cost": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "ok": True,
                "note": "skipped (--resume)",
                "_kind": "neon",
            }
        )
    else:
        rc, dt, cost, tin, tout = run_neon_stage(
            stage_name="plan",
            piece_name="plan",
            instruction_rel="recipe/prompts/plan.md",
            scene_rel=scene_rel,
            images=[f"{scene_rel}/photo.png"],
            labels=["photo"],
            root_dir=root_dir,
            traj_dir=traj_dir,
            env=env,
        )
        note = ""
        if not is_valid_json(scene_json):
            print("[plan] scene.json invalid or missing; retrying once...", flush=True)
            rc2, dt2, cost2, tin2, tout2 = run_neon_stage(
                stage_name="plan",
                piece_name="plan",
                instruction_rel="recipe/prompts/plan.md",
                scene_rel=scene_rel,
                images=[f"{scene_rel}/photo.png"],
                labels=["photo"],
                root_dir=root_dir,
                traj_dir=traj_dir,
                env=env,
            )
            rc = rc2
            dt += dt2
            cost += cost2
            tin += tin2
            tout += tout2
            note = "retried once"

        plan_ok = is_valid_json(scene_json)
        if not plan_ok:
            note = (note + "; " if note else "") + f"scene.json invalid (exit {rc})"

        stages.append(
            {
                "stage": "plan",
                "seconds": round(dt, 2),
                "cost": round(cost, 6),
                "tokens_in": tin,
                "tokens_out": tout,
                "ok": plan_ok,
                "note": note,
                "_kind": "neon",
            }
        )

        if not plan_ok:
            write_and_print_summary(stages, out_dir)
            return 1

    # 2. pieces (+ library if present)
    stages.append(run_pieces_stage("pieces_0", scene_dir, scene_rel, root_dir, env))
    if has_non_empty_list(scene_json, "library"):
        stages.append(run_library_stage("library_0", scene_rel, root_dir, env))

    # 3. build 0
    build_0 = run_build_stage("build_0", 0, scene_rel, root_dir, env)
    stages.append(build_0)
    if not build_0["ok"]:
        print("[build_0] failed; stopping run", flush=True)
        write_and_print_summary(stages, out_dir)
        return 1

    # 4. refine rounds
    for r in range(1, args.rounds + 1):
        prev_rel = f"{scene_rel}/out/round_{r - 1}"
        prev_dir = out_dir / f"round_{r - 1}"

        if not (prev_dir / "v_Photo.jpg").is_file():
            print(
                f"[refine_{r}] skipped (no v_Photo.jpg in {prev_dir.name})",
                flush=True,
            )
            stages.append(
                {
                    "stage": f"refine_{r}",
                    "seconds": 0.0,
                    "cost": 0.0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "ok": False,
                    "note": f"skipped (no v_Photo.jpg in {prev_dir.name})",
                    "_kind": "neon",
                }
            )
        else:
            backup_path = out_dir / f"scene_round_{r - 1}.json"
            shutil.copy2(scene_json, backup_path)

            candidates = [
                (scene_dir / "photo.png", f"{scene_rel}/photo.png", "photo"),
                (prev_dir / "v_Photo.jpg", f"{prev_rel}/v_Photo.jpg", "build_photo_view"),
                (prev_dir / "v_Compare.jpg", f"{prev_rel}/v_Compare.jpg", "build_compare"),
                (prev_dir / "v_Orbit.jpg", f"{prev_rel}/v_Orbit.jpg", "build_orbit"),
                (prev_dir / "v_Top.jpg", f"{prev_rel}/v_Top.jpg", "build_top"),
                (prev_dir / "v_Drone.jpg", f"{prev_rel}/v_Drone.jpg", "build_drone"),
            ]
            if (prev_dir / "v_Walk.jpg").is_file():
                candidates.append(
                    (prev_dir / "v_Walk.jpg", f"{prev_rel}/v_Walk.jpg", "build_walk")
                )
            elif (prev_dir / "v_Standing.jpg").is_file():
                candidates.append(
                    (
                        prev_dir / "v_Standing.jpg",
                        f"{prev_rel}/v_Standing.jpg",
                        "build_standing",
                    )
                )
            images = [rel for abs_p, rel, _ in candidates if abs_p.is_file()]
            labels = [lbl for abs_p, _, lbl in candidates if abs_p.is_file()]

            rc, dt, cost, tin, tout = run_neon_stage(
                stage_name=f"refine_{r}",
                piece_name="refine",
                instruction_rel="recipe/prompts/refine.md",
                scene_rel=scene_rel,
                images=images,
                labels=labels,
                root_dir=root_dir,
                traj_dir=traj_dir,
                env=env,
            )

            refine_ok = is_valid_json(scene_json)
            refine_note = ""
            if not refine_ok:
                print(
                    f"[refine_{r}] scene.json invalid; restoring {backup_path.name}",
                    flush=True,
                )
                shutil.copy2(backup_path, scene_json)
                refine_note = f"invalid JSON (exit {rc}); restored {backup_path.name}"
            elif rc != 0:
                refine_ok = False
                refine_note = f"exit {rc}"

            stages.append(
                {
                    "stage": f"refine_{r}",
                    "seconds": round(dt, 2),
                    "cost": round(cost, 6),
                    "tokens_in": tin,
                    "tokens_out": tout,
                    "ok": refine_ok,
                    "note": refine_note,
                    "_kind": "neon",
                }
            )

        stages.append(
            run_pieces_stage(f"pieces_{r}", scene_dir, scene_rel, root_dir, env)
        )
        if has_non_empty_list(scene_json, "library"):
            stages.append(run_library_stage(f"library_{r}", scene_rel, root_dir, env))
        build_r = run_build_stage(f"build_{r}", r, scene_rel, root_dir, env)
        stages.append(build_r)
        if not build_r["ok"]:
            print(f"[build_{r}] failed; stopping run", flush=True)
            write_and_print_summary(stages, out_dir)
            return 1

    write_and_print_summary(stages, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
