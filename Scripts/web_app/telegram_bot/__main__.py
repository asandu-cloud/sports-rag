"""``PYTHONPATH=Scripts .venv/bin/python -m web_app.telegram_bot [--once | --check]`` (tracker D143 phase 3)."""
import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from web_app.telegram_bot import runner

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="web_app.telegram_bot", description="The SpixTracker bot job.")
    parser.add_argument("--once", action="store_true", help="one cycle: new commands, then one sending round")
    parser.add_argument("--check", action="store_true", help="ask Telegram for the bot's name, to test the token")
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    return runner.check() if args.check else runner.run(once=args.once)


if __name__ == "__main__":
    sys.exit(main())
