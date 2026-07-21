import argparse

from .cli.vision import run as run_vision
from .vision import run_direction_test


def main():
    parser = argparse.ArgumentParser(
        prog="ff7-piano",
        description="Real-time vision assistant for the FF7 Rebirth piano minigame.",
    )
    parser.add_argument(
        "mode",
        choices=["vision", "test"],
        help="Execution mode.",
    )
    parser.add_argument("wheel", nargs="?", choices=["L", "R", "l", "r"], help="Test wheel.")
    parser.add_argument("direction", nargs="?", help="Test direction: N, NE, E, SE, S, SW, W, NW.")
    args = parser.parse_args()

    if args.mode == "vision":
        run_vision()
    else:
        if not args.wheel or not args.direction:
            parser.error("test mode requires wheel and direction, for example: ff7-piano test L NE")
        try:
            run_direction_test(args.wheel, args.direction)
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
