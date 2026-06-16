import argparse
import os
import pprint

import HEMS


THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def default_data_path():
    return os.path.join(THIS_DIR, "data", "rtp.csv")


def default_pretrained_path():
    return os.path.join(THIS_DIR, "saved_nets", "rtp_20_10_90_2_2")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the released smart-home-energy-trading-with-DRL code as-is."
    )
    parser.add_argument(
        "--mode",
        choices=["pretrained", "train"],
        default="pretrained",
        help="Use the bundled pretrained model or train from scratch with the original HEMS class.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
        help="Episode count for train mode.",
    )
    parser.add_argument(
        "--battery",
        type=float,
        default=20.0,
        help="Battery size in kWh for train mode.",
    )
    parser.add_argument(
        "--pmax-kw",
        type=float,
        default=6.0,
        help="Battery charge/discharge power in kW for train mode.",
    )
    parser.add_argument(
        "--eff",
        type=float,
        default=0.9,
        help="Battery efficiency for train mode.",
    )
    parser.add_argument(
        "--data-path",
        default=default_data_path(),
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--pretrained-path",
        default=default_pretrained_path(),
        help="Path to a saved_nets model directory for pretrained mode.",
    )
    return parser.parse_args(argv)


def run_pretrained(pretrained_path):
    manager = HEMS.HEMS(load=True, path=pretrained_path)
    return manager.test()


def run_training(data_path, episodes, battery, pmax_kw, eff):
    manager = HEMS.HEMS(
        data_path=data_path,
        battery=battery,
        max_en=pmax_kw / 4.0,
        eff=eff,
    )
    manager.train(n_episodes=episodes)
    return manager.test()


def main(argv=None):
    args = parse_args(argv)

    if args.mode == "pretrained":
        results = run_pretrained(args.pretrained_path)
    else:
        results = run_training(
            data_path=args.data_path,
            episodes=args.episodes,
            battery=args.battery,
            pmax_kw=args.pmax_kw,
            eff=args.eff,
        )

    print("\nReturned results:")
    pprint.pprint(results)


if __name__ == "__main__":
    main()
