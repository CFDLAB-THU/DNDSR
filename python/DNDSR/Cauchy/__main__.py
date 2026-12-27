"""Run with python -m DNDSR.Cauchy case.json."""

import argparse

from .driver import pyCauchy


def main():
    parser = argparse.ArgumentParser(prog="pyCauchy")
    parser.add_argument("config")
    parser.add_argument("--restart")
    parser.add_argument("--restart-mode", choices=("resume", "meansOnly"), default="resume")
    options = parser.parse_args()
    return pyCauchy(options.config, restart=options.restart,
                    means_only=options.restart_mode == "meansOnly")


if __name__ == "__main__":
    raise SystemExit(main())
