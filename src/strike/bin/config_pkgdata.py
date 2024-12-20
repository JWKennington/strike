"""Script for configuring package data from the commandline

This script is used to configure the package data from the commandline. It
supports the following commands:

```bash
# Set the data directory path
strike-config set --path /path/to/data

# Get the data directory path
strike-config get

# Check if data is available at the given path
strike-config check --path /path/to/data

# Setup data using test data (WARNING will download files)
strike-config set --path /path/to/data --setup
```
"""

import argparse

from strike.utilities import data


def parse_args():
    """Parse commandline arguments"""
    parser = argparse.ArgumentParser(
        description="Configure package data from the commandline"
    )

    # Add subparsers
    subparsers = parser.add_subparsers(dest="command")

    # Add subparser for command "set"
    parser_set = subparsers.add_parser("set")
    # Add argument for "path"
    parser_set.add_argument(
        "--path",
        type=str,
        default=data.PATH_DEFAULT,
        help="The path to set the data directory to",
    )
    # Add optional argument for --setup
    parser_set.add_argument(
        "--setup",
        action="store_true",
        default=False,
        help="Whether to setup the data directory using testing data",
    )

    # Add subparser for command "get"
    parser_get = subparsers.add_parser("get")
    # Add argument for "--path" defaulted to True
    parser_get.add_argument(
        "--path",
        action="store_true",
        default=True,
        help="Get the path to the data directory",
    )

    # Add subparser for command "check"
    parser_check = subparsers.add_parser("check")
    # Add optional argument for "--path" which is the path to check
    parser_check.add_argument(
        "--path",
        type=str,
        help="The path to check if data is available",
    )

    return parser.parse_args()


def main():
    """Main"""
    # Get args
    args = parse_args()

    # Run command set
    if args.command == "set":

        # Check if --setup is True, used for testing
        if args.setup:
            data.setup_sample_data(path=args.path)

        # Not testing, just set the path
        else:
            data.set_data_path(path=args.path)

    # Run command get
    elif args.command == "get":
        print(f"Strike Data Dir: {data.get_data_root_path()}")

    # Run command check
    elif args.command == "check":
        print(
            f"Strike Data Dir Status [{data.get_data_root_path()}]: {data.is_data_available()}"
        )

    # Raise for unknown command
    else:
        raise ValueError(f"Invalid command: {args.command}")


if __name__ == "__main__":
    main()
