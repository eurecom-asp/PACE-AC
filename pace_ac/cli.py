import argparse
import sys
from .pipeline import single, batch


def main():
    parser = argparse.ArgumentParser(description="PACE-AC conversion tools.")
    parser.add_argument("command", choices=["convert", "batch"])
    command = parser.parse_args(sys.argv[1:2]).command
    (single if command == "convert" else batch)(sys.argv[2:])


def add_solver_options(parser):
    from pace_ac.pipeline import defaults
    parser.add_argument(
        "--uot-solver",
        choices=("legacy", "stabilized", "log-domain"),
        default=defaults()["uot_solver"],
        help="Transport solver (default: log-domain).",
    )
    parser.add_argument(
        "--uot-failure-policy",
        choices=("error", "no-edit"),
        help="Default: preserve the legacy output or reject a failed stable solve.",
    )


def solver_arguments(args):
    flags = ["--uot-solver", args.uot_solver]
    if args.uot_failure_policy is not None:
        flags += ["--uot-failure-policy", args.uot_failure_policy]
    return flags
