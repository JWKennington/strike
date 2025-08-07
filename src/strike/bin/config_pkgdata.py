"""# strike-config

**strike-config** is a command-line utility for managing Strike's data storage
configuration.

## Getting Started

The simplest way to configure Strike is to set a data directory:

```bash
# Set the data directory
strike-config set --path /path/to/data

# Verify your configuration
strike-config check
```

This creates a configuration file with your data path. You can quickly retrieve it
anytime:

```bash
strike-config get
# Output: /path/to/data
```

## Understanding Scopes

Scopes allow you to maintain multiple separate data configurations - useful for
different projects, testing environments, or specific use cases.

### Configuration Structure

A scoped configuration looks like this:

```yaml
scopes:
  default: production  # The default scope to use
  production:          # A named scope
    data_dir: /path/to/production/data
  testing:             # Another scope
    data_dir: /path/to/test/data
  development:         # A third scope
    data_dir: /home/user/strike/dev/data
```

## Managing Scopes

### Creating and Using Scopes

To create a new scope and assign a data directory to it:

```bash
# Create a new scope named 'project-x'
strike-config scope create project-x /path/to/project-x/data
```

After creating scopes, you can set up different data directories for each one:

```bash
# Set data directory for a specific scope
strike-config set --path /updated/path --scope project-x
```

You can then perform operations against a specific scope:

```bash
# Check data files in a specific scope
strike-config check --scope project-x

# Get data directory for a specific scope
strike-config get --scope project-x
```

### Setting the Default Scope

By setting a default scope, you can run commands without specifying `--scope` every
time:

```bash
# Set 'project-x' as the default scope
strike-config scope set-default project-x

# Now this command uses project-x scope automatically
strike-config get
```

### Listing and Managing Scopes

To see all available scopes and which one is set as default:

```bash
strike-config scope list
# Output:
# Configured scopes:
#   development: /home/user/strike/dev/data
#   production (default): /path/to/production/data
#   testing: /path/to/test/data
```

You can also get or check just the default scope:

```bash
strike-config scope get-default
# Output: production
```

To remove a scope when no longer needed:

```bash
strike-config scope delete testing
```

### Sample Data Setup

Quickly download and set up sample data for testing:

```bash
# Download sample data to default scope
strike-config set --setup

# Or download to a specific scope
strike-config set --setup --scope testing
```

## Configuration Locations

Strike looks for configuration in these locations (in order of precedence):

1. **Environment variable**: `STRIKE_CONFIG_PATH` (if set)
2. **User configuration**: `~/.config/strike/config.yaml` on Linux/macOS or
`%APPDATA%\\strike\\config.yaml` on Windows
3. **System-wide configuration**: `/etc/xdg/strike/config.yaml` on Linux/macOS

### System-wide Configuration

For multi-user setups, administrators can configure Strike system-wide:

```bash
# Set system-wide configuration (requires admin privileges)
sudo strike-config --system set --path /opt/shared/strike/data

# Create scopes in system config
sudo strike-config --system scope create shared /opt/shared/strike/data
sudo strike-config --system scope set-default shared
```

All users will see this configuration unless they define their own user-level config.

### Environment Variable Override

For CI/CD pipelines or temporary configurations, override the config location:

```bash
export STRIKE_CONFIG_PATH=/path/to/custom-config.yaml
strike-config get
```

This takes precedence over both user and system configuration.

## Best Practices

1. **Project-specific scopes**: Create a scope for each project to isolate data
2. **Use default scope wisely**: Set your most commonly used scope as default
3. **Verify after setup**: Always run `strike-config check` after configuration changes
4. **CI/CD usage**: Use environment variable override in automated workflows

The scope-based configuration system makes Strike flexible for various workflows
while maintaining compatibility with legacy configurations.
"""

import argparse

from strike.utilities import data


def parse_args():
    """Parse args"""
    p = argparse.ArgumentParser(
        prog="strike-config", description="Configure Strike data directory"
    )
    p.add_argument(
        "--system",
        action="store_true",
        help="store config in system-wide location (requires privileges)",
    )

    sub = p.add_subparsers(dest="command", required=True)

    # Set command
    sp_set = sub.add_parser("set", help="set data-dir (and optionally download)")
    sp_set.add_argument(
        "--path",
        help="where to store data (default from config or best-practice)",
        default=None,
    )
    sp_set.add_argument(
        "--setup", action="store_true", help="download & unpack sample data to data-dir"
    )
    sp_set.add_argument(
        "--scope",
        help="scope to use (default is the default scope or 'test')",
        default=None,
    )

    # Get command
    sp_get = sub.add_parser("get", help="print current data-dir")
    sp_get.add_argument(
        "--scope",
        help="scope to use (default is the default scope)",
        default=None,
    )

    # Check command
    sp_check = sub.add_parser("check", help="verify data availability")
    sp_check.add_argument(
        "--scope",
        help="scope to use (default is the default scope)",
        default=None,
    )

    # Scope management commands
    sp_scope = sub.add_parser("scope", help="manage scopes")
    scope_sub = sp_scope.add_subparsers(dest="scope_command", required=True)

    # Create scope
    sp_create = scope_sub.add_parser("create", help="create a new scope")
    sp_create.add_argument("name", help="name of the scope")
    sp_create.add_argument("path", help="path to the data directory for this scope")

    # List scopes
    sp_list = scope_sub.add_parser("list", help="list all scopes")
    sp_list.add_argument(
        "--json",
        action="store_true",
        help="output in JSON format",
    )

    # Get default scope
    scope_sub.add_parser("get-default", help="get the default scope")

    # Set default scope
    sp_set_default = scope_sub.add_parser("set-default", help="set the default scope")
    sp_set_default.add_argument("name", help="name of the scope to set as default")

    # Delete scope
    sp_delete = scope_sub.add_parser("delete", help="delete a scope")
    sp_delete.add_argument("name", help="name of the scope to delete")

    args = p.parse_args()

    return args


def main():
    """Main function to handle command-line arguments and execute actions."""
    args = parse_args()

    # Determine storage scope
    system = args.system

    if args.command == "set":
        if args.setup:
            data.setup_sample_data(path=args.path, scope=args.scope, system=system)
            print("✓ Sample data unpacked and config updated.")
        else:
            data.set_data_path(path=args.path, scope=args.scope, system=system)
            root = data.get_data_root_path(scope=args.scope, system=system)
            scope_msg = f" for scope '{args.scope}'" if args.scope else ""
            print(f"✓ data_dir{scope_msg} set to {root}")

    elif args.command == "get":
        root = data.get_data_root_path(
            scope=getattr(args, "scope", None), system=system
        )
        print(root)

    elif args.command == "check":
        root = data.get_data_root_path(
            scope=getattr(args, "scope", None), system=system
        )
        ok = data.is_data_available(
            path=None, scope=getattr(args, "scope", None), system=system
        )
        status = "OK" if ok else "MISSING FILES"
        scope_msg = (
            f" (scope: {args.scope})" if hasattr(args, "scope") and args.scope else ""
        )
        print(f"{status}: {root}{scope_msg}")

    elif args.command == "scope":
        if args.scope_command == "create":
            try:
                data.create_scope(args.name, args.path, system=system)
                print(f"✓ Created scope '{args.name}' with data_dir: {args.path}")
            except ValueError as e:
                print(f"Error: {e}")
                import sys

                sys.exit(1)

        elif args.scope_command == "list":
            scopes = data.list_scopes(system=system)
            if args.json:
                import json

                print(json.dumps(scopes, indent=2))
            else:
                if not scopes:
                    print("No scopes defined.")
                else:
                    default_scope = scopes.get("default")
                    print("Configured scopes:")
                    for name, config in scopes.items():
                        if name == "default":
                            continue
                        default_mark = " (default)" if name == default_scope else ""
                        if isinstance(config, dict) and "data_dir" in config:
                            print(f"  {name}{default_mark}: {config['data_dir']}")
                        else:
                            print(f"  {name}{default_mark}: {config}")

        elif args.scope_command == "get-default":
            default_scope = data.get_default_scope(system=system)
            if default_scope:
                print(f"Default scope: {default_scope}")
            else:
                print("No default scope set.")

        elif args.scope_command == "set-default":
            try:
                data.set_default_scope(args.name, system=system)
                print(f"✓ Set default scope to '{args.name}'")
            except ValueError as e:
                print(f"Error: {e}")
                import sys

                sys.exit(1)

        elif args.scope_command == "delete":
            try:
                data.delete_scope(args.name, system=system)
                print(f"✓ Deleted scope '{args.name}'")
            except ValueError as e:
                print(f"Error: {e}")
                import sys

                sys.exit(1)


if __name__ == "__main__":
    main()
