"""Utilities for checking, setting, and getting data file paths and env vars.
Also contains utilities for downloading a set of sample files for testing
"""

from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
import urllib
import urllib.request
from pathlib import Path
from typing import Optional, Union

import yaml  # type: ignore
from platformdirs import site_config_dir, user_config_dir, user_data_dir

APP_NAME = "strike"
FILE_NAME = "config.yaml"
ENV_OVERRIDE = "STRIKE_CONFIG_PATH"

# Constants for default download location using GitLab v4 api with lfs=True
PUBLIC_FILE_URL_BASE = "https://git.ligo.org"
PUBLIC_FILE_PROJECT_ID = 17143
PUBLIC_FILE_REMOTE_PATH = "share/strike/StrikeData.tar.gz"
PATH_DEFAULT = Path(user_data_dir(APP_NAME)) / "data"

# Defining the required data files
FILE_H1K1_P_INST_G_H_D = "H1K1_p_of_instruments_given_H_d.h5"
FILE_H1K1L1_P_INST_G_H_D = "H1K1L1_p_of_instruments_given_H_d.h5"
FILE_H1K1V1_P_INST_G_H_D = "H1K1V1_p_of_instruments_given_H_d.h5"
FILE_H1K1L1V1_P_INST_G_H_D = "H1K1L1V1_p_of_instruments_given_H_d.h5"
FILE_H1L1_P_INST_G_H_D = "H1L1_p_of_instruments_given_H_d.h5"
FILE_H1L1V1_P_INST_G_H_D = "H1L1V1_p_of_instruments_given_H_d.h5"
FILE_H1V1_P_INST_G_H_D = "H1V1_p_of_instruments_given_H_d.h5"
FILE_K1L1_P_INST_G_H_D = "K1L1_p_of_instruments_given_H_d.h5"
FILE_K1L1V1_P_INST_G_H_D = "K1L1V1_p_of_instruments_given_H_d.h5"
FILE_K1V1_P_INST_G_H_D = "K1V1_p_of_instruments_given_H_d.h5"
FILE_L1V1_P_INST_G_H_D = "L1V1_p_of_instruments_given_H_d.h5"
FILE_INSPIRAL_DTDPHI_PDF = "inspiral_dtdphi_pdf.h5"

# Define required files
REQUIRED_FILES = [
    FILE_H1K1_P_INST_G_H_D,
    FILE_H1K1L1_P_INST_G_H_D,
    FILE_H1K1V1_P_INST_G_H_D,
    FILE_H1K1L1V1_P_INST_G_H_D,
    FILE_H1L1_P_INST_G_H_D,
    FILE_H1L1V1_P_INST_G_H_D,
    FILE_H1V1_P_INST_G_H_D,
    FILE_K1L1_P_INST_G_H_D,
    FILE_K1L1V1_P_INST_G_H_D,
    FILE_K1V1_P_INST_G_H_D,
    FILE_L1V1_P_INST_G_H_D,
    FILE_INSPIRAL_DTDPHI_PDF,
]


class IfoCombo:
    """Enumeration of IfoCombinatinos used as keys in several dicts throughout strike"""

    HK = ("H1", "K1")
    HKL = ("H1", "K1", "L1")
    HKV = ("H1", "K1", "V1")
    HL = ("H1", "L1")
    HV = ("H1", "V1")
    HLV = ("H1", "L1", "V1")
    HKLV = ("H1", "K1", "L1", "V1")
    KL = ("K1", "L1")
    KLV = ("K1", "L1", "V1")
    KV = ("K1", "V1")
    LV = ("L1", "V1")


def _paths():
    """Return site-wide and user-specific config file paths."""
    return {
        "site": Path(site_config_dir(APP_NAME)) / FILE_NAME,
        "user": Path(user_config_dir(APP_NAME)) / FILE_NAME,
    }


def _config_file_path(system: bool = False) -> Path:
    """
    Determine the single config file path.
    Priority:
      1. ENV_OVERRIDE env var
      2. site-wide (if system=True)
      3. user config
    """
    # 1) environment override
    env = os.environ.get(ENV_OVERRIDE)
    if env:
        return Path(env)

    paths = _paths()
    # 2) site-wide
    if system:
        return paths["site"]
    # 3) user
    return paths["user"]


def load_config(system: bool = False) -> dict:
    """
    Load YAML config from the single config file (if exists), else return {}.
    """
    cfg_file = _config_file_path(system)
    if cfg_file.is_file():
        return yaml.safe_load(cfg_file.read_text()) or {}
    return {}


def get_scope_data_dir(scope: Optional[str] = None, system: bool = False) -> str:
    """
    Get data directory for a specified scope or the default scope.

    Args:
        scope: The name of the scope to use. If None, use the default scope.
        system: Whether to use the system config or user config.

    Returns:
        Path to the data directory for the specified scope.
    """
    config = load_config(system)

    # Check if scopes are configured
    if "scopes" not in config:
        # Fall back to old format if no scopes defined
        return config.get("paths", {}).get("data_dir", "")

    # If no scope specified, use the default scope
    if scope is None:
        default_scope = config["scopes"].get("default")
        if default_scope is None:
            # If no default scope is set, use "test" scope
            scope = "test"
        else:
            scope = default_scope

    # Get the scope configuration
    if scope not in config["scopes"]:
        raise ValueError(f"Scope '{scope}' not found in configuration")

    # Return the data directory for the scope
    return config["scopes"][scope].get("data_dir", "")


def save_config(cfg: dict, system: bool = False) -> Path:
    """
    Save cfg to the single config file (creating dirs as needed), return path.
    """
    cfg_file = _config_file_path(system)
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(yaml.safe_dump(cfg))
    return cfg_file


def get_lfs_file(
    project_id: int, remote_path: str, download_path: Union[str, Path]
) -> None:
    epath = urllib.parse.quote_plus(remote_path)  # type: ignore
    url = (
        f"{PUBLIC_FILE_URL_BASE}/api/v4/projects/{project_id}"
        f"/repository/files/{epath}/raw?lfs=true"
    )
    urllib.request.urlretrieve(url, download_path)  # noqa: S310


def get_data_root_path(scope: Optional[str] = None, system: bool = False) -> Path:
    """Return the configured data_dir for the specified scope, or PATH_DEFAULT.

    Args:
        scope: The name of the scope to use. If None, use the default scope.
        system: Whether to use the system config or user config.

    Returns:
        Path to the data directory for the specified scope.
    """
    # First try to get scoped data dir
    data_dir = get_scope_data_dir(scope=scope, system=system)
    if data_dir:
        return Path(data_dir)

    # Fallback to legacy config
    cfg = load_config(system=system)
    return Path(cfg.get("paths", {}).get("data_dir", PATH_DEFAULT))


def get_data_file_path(
    file_name: str, scope: Optional[str] = None, system: bool = False
) -> Path:
    """Get the full path to a data file in the specified scope.

    Args:
        file_name: The name of the file
        scope: The name of the scope to use. If None, use the default scope.
        system: Whether to use the system config or user config.

    Returns:
        The full path to the data file
    """
    return get_data_root_path(scope=scope, system=system) / file_name


def set_data_path(
    path: Union[str, Path], scope: Optional[str] = None, system: bool = False
) -> None:
    """Set the data directory for the specified scope.

    Args:
        path: The path to set as the data directory
        scope: The name of the scope to use. If None, use the default scope or create
        "test" scope.
        system: Whether to use the system config or user config.
    """
    cfg = load_config(system=system)

    # If no scopes exist yet, initialize the scopes structure
    if "scopes" not in cfg:
        # Check if we have legacy config
        if "paths" in cfg and "data_dir" in cfg["paths"]:
            # Migrate legacy config to scopes
            legacy_path = cfg["paths"]["data_dir"]
            cfg["scopes"] = {"default": "test", "test": {"data_dir": legacy_path}}
            # Remove legacy path entry
            del cfg["paths"]["data_dir"]
            if not cfg["paths"]:
                del cfg["paths"]
        else:
            # Create new scopes structure with default pointing to test
            cfg["scopes"] = {"default": "test"}

    # If no scope specified, use default scope
    if scope is None:
        if "default" in cfg["scopes"]:
            scope = cfg["scopes"]["default"]
        else:
            scope = "test"
            cfg["scopes"]["default"] = scope

    # Ensure the scope exists
    if scope not in cfg["scopes"]:
        cfg["scopes"][scope] = {}

    # Update the data directory for the scope
    cfg["scopes"][scope]["data_dir"] = str(path)
    save_config(cfg, system=system)


def setup_sample_data(
    path: Optional[Union[str, Path]] = None,
    scope: Optional[str] = None,
    system: bool = False,
) -> None:
    """
    Download and extract the sample data to the given path,
    but do nothing if all files are already present.

    Args:
        path: The path to set as the data directory. If None, use PATH_DEFAULT.
        scope: The name of the scope to use. If None, use the default scope or create
        "test" scope.
        system: Whether to use the system config or user config.
    """
    target = Path(path or PATH_DEFAULT)
    target.mkdir(parents=True, exist_ok=True)

    # Skip download if already all present
    if is_data_available(path=target):
        # ensure the config still points here
        set_data_path(target, scope=scope, system=system)
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        archive = tmpdir / "StrikeData.tar.gz"
        get_lfs_file(PUBLIC_FILE_PROJECT_ID, PUBLIC_FILE_REMOTE_PATH, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(tmpdir)  # noqa: S202
        for fname in REQUIRED_FILES:
            shutil.move(str(tmpdir / "Strike" / fname), str(target / fname))

    set_data_path(target, scope=scope, system=system)


def is_data_available(
    path: Optional[Union[str, Path]] = None,
    scope: Optional[str] = None,
    system: bool = False,
) -> bool:
    """
    Check if all required data files are available in the specified path or scope.

    Args:
        path: The path to check. If None, use the configured data directory for the
        scope.
        scope: The name of the scope to use. If None, use the default scope.
        system: Whether to use the system config or user config.

    Returns:
        True if all required data files are available, False otherwise.
    """
    root = Path(path or get_data_root_path(scope=scope, system=system))
    return all((root / f).exists() for f in REQUIRED_FILES)


def create_scope(name: str, data_dir: Union[str, Path], system: bool = False) -> None:
    """
    Create a new scope with the specified name and data directory.

    Args:
        name: The name of the scope to create
        data_dir: The data directory for the scope
        system: Whether to use the system config or user config

    Raises:
        ValueError: If a scope with the same name already exists
    """
    cfg = load_config(system=system)

    # Initialize scopes if needed
    if "scopes" not in cfg:
        cfg["scopes"] = {}

    # Check if scope already exists
    if name in cfg["scopes"]:
        raise ValueError(f"Scope '{name}' already exists")

    # Create the scope
    cfg["scopes"][name] = {"data_dir": str(data_dir)}

    # If this is the first scope, make it the default
    if "default" not in cfg["scopes"] or len(cfg["scopes"]) == 1:
        cfg["scopes"]["default"] = name

    save_config(cfg, system=system)


def delete_scope(name: str, system: bool = False) -> None:
    """
    Delete a scope with the specified name.

    Args:
        name: The name of the scope to delete
        system: Whether to use the system config or user config

    Raises:
        ValueError: If the scope does not exist or is the default scope
    """
    cfg = load_config(system=system)

    # Check if scopes are configured
    if "scopes" not in cfg:
        raise ValueError("No scopes defined in configuration")

    # Check if scope exists
    if name not in cfg["scopes"]:
        raise ValueError(f"Scope '{name}' not found in configuration")

    # Check if scope is default
    if "default" in cfg["scopes"] and cfg["scopes"]["default"] == name:
        raise ValueError(
            f"Cannot delete default scope '{name}'. Set a different default first."
        )

    # Delete the scope
    del cfg["scopes"][name]

    save_config(cfg, system=system)


def list_scopes(system: bool = False) -> dict:
    """
    List all configured scopes.

    Args:
        system: Whether to use the system config or user config

    Returns:
        Dictionary of scopes and their configurations
    """
    cfg = load_config(system=system)

    # Check if scopes are configured
    if "scopes" not in cfg:
        return {}

    return cfg["scopes"]


def get_default_scope(system: bool = False) -> Optional[str]:
    """
    Get the name of the default scope.

    Args:
        system: Whether to use the system config or user config

    Returns:
        The name of the default scope, or None if no default is set
    """
    cfg = load_config(system=system)

    # Check if scopes are configured
    if "scopes" not in cfg:
        return None

    return cfg["scopes"].get("default")


def set_default_scope(name: str, system: bool = False) -> None:
    """
    Set the default scope.

    Args:
        name: The name of the scope to set as default
        system: Whether to use the system config or user config

    Raises:
        ValueError: If the scope does not exist
    """
    cfg = load_config(system=system)

    # Check if scopes are configured
    if "scopes" not in cfg:
        raise ValueError("No scopes defined in configuration")

    # Check if scope exists
    if name not in cfg["scopes"]:
        raise ValueError(f"Scope '{name}' not found in configuration")

    # Set default scope
    cfg["scopes"]["default"] = name

    save_config(cfg, system=system)
