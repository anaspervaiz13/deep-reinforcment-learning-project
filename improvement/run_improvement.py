import argparse
from datetime import datetime
import json
import os
import pprint
import sys


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
ORIGINAL_REPO_DIR = os.path.join(ROOT_DIR, "original repo")
if ORIGINAL_REPO_DIR not in sys.path:
    sys.path.insert(0, ORIGINAL_REPO_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import HEMS as hems_module
import dqn as upstream_dqn
import ddqn as improvement_ddqn


def default_data_path():
    return os.path.join(ORIGINAL_REPO_DIR, "data", "rtp.csv")


def default_results_dir():
    return os.path.join(THIS_DIR, "results")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run improvement experiments on top of the released smart-home energy trading code."
    )
    parser.add_argument("--agent", choices=["dqn", "ddqn"], default="ddqn")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--battery", type=float, default=20.0)
    parser.add_argument("--pmax-kw", type=float, default=6.0)
    parser.add_argument("--eff", type=float, default=0.9)
    parser.add_argument("--data-path", default=default_data_path())
    parser.add_argument("--results-dir", default=default_results_dir())
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--tag", default="")
    return parser.parse_args(argv)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def choose_agent_module(agent_name):
    if agent_name == "ddqn":
        return improvement_ddqn
    return upstream_dqn


def run_training(agent_name, data_path, episodes, battery, pmax_kw, eff, save_dir=None):
    agent_module = choose_agent_module(agent_name)
    hems_module.dqn = agent_module

    manager = hems_module.HEMS(
        data_path=data_path,
        battery=battery,
        max_en=pmax_kw / 4.0,
        eff=eff,
    )
    manager.train(n_episodes=episodes)
    results = manager.test()

    model_dir = None
    if save_dir is not None:
        model_dir = os.path.join(save_dir, "model")
        if not os.path.exists(model_dir):
            manager.save(model_dir)

    return results, model_dir


def build_record(args, results, model_dir):
    dqn_cost, compare_cost, second_baseline, no_pv_no_battery = results
    return {
        "timestamp": datetime.now().isoformat(),
        "agent": args.agent,
        "episodes": args.episodes,
        "battery_kwh": args.battery,
        "pmax_kw": args.pmax_kw,
        "efficiency": args.eff,
        "data_path": args.data_path,
        "raw_results": [float(x) for x in results],
        "absolute_costs": {
            "dqn": round(abs(float(dqn_cost)), 2),
            "compare": round(abs(float(compare_cost)), 2),
            "second_baseline": round(abs(float(second_baseline)), 2),
            "no_pv_no_battery": round(abs(float(no_pv_no_battery)), 2),
        },
        "model_dir": model_dir,
    }


def save_record(record, results_dir, tag):
    ensure_dir(results_dir)
    suffix = f"_{tag}" if tag else ""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, f"{timestamp}_{record['agent']}{suffix}")
    ensure_dir(run_dir)

    with open(os.path.join(run_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    with open(os.path.join(run_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("Improvement Experiment Summary\n")
        f.write(f"Agent: {record['agent']}\n")
        f.write(f"Episodes: {record['episodes']}\n")
        f.write(f"Battery: {record['battery_kwh']} kWh\n")
        f.write(f"Pmax: {record['pmax_kw']} kW\n")
        f.write(f"Efficiency: {record['efficiency']}\n")
        f.write(f"Absolute DQN cost: {record['absolute_costs']['dqn']}\n")
        f.write(f"Absolute compare cost: {record['absolute_costs']['compare']}\n")
        f.write(f"Absolute second baseline cost: {record['absolute_costs']['second_baseline']}\n")

    return run_dir


def main(argv=None):
    args = parse_args(argv)
    save_dir = None
    if args.save_model:
        ensure_dir(args.results_dir)
        save_dir = os.path.join(args.results_dir, "tmp_save")
        ensure_dir(save_dir)

    results, model_dir = run_training(
        agent_name=args.agent,
        data_path=args.data_path,
        episodes=args.episodes,
        battery=args.battery,
        pmax_kw=args.pmax_kw,
        eff=args.eff,
        save_dir=save_dir,
    )

    record = build_record(args, results, model_dir)
    run_dir = save_record(record, args.results_dir, args.tag)

    print("\nReturned results:")
    pprint.pprint(results)
    print(f"\nSaved result artifacts to: {run_dir}")


if __name__ == "__main__":
    main()
