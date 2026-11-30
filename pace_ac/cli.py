import argparse
import sys
from .pipeline import single, batch


def main():
    parser = argparse.ArgumentParser(description="PACE-AC conversion tools.")
    parser.add_argument("command", choices=["convert", "batch"])
    command = parser.parse_args(sys.argv[1:2]).command
    (single if command == "convert" else batch)(sys.argv[2:])
