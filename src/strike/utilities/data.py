"""Utilities for checking, setting, and getting data file paths and env vars.
Also contains utilities for downloading a set of sample files for testing
"""

import os
import shutil
import tempfile
import urllib
import urllib.request
import tarfile
from pathlib import Path
from typing import Optional, Union

ENV_VAR_STRIKE_DATA = "STRIKE_DATA_PATH"

# Constants for default download location using GitLab v4 api with lfs=True
PUBLIC_FILE_URL_BASE = "https://git.ligo.org"
PUBLIC_FILE_PROJECT_ID = 17143
PUBLIC_FILE_REMOTE_PATH = "share/strike/StrikeData.tar.gz"
PATH_DEFAULT = Path("~/strike_data").expanduser()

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


def get_lfs_file(
    project_id: int, remote_path: str, download_path: Union[str, Path]
) -> str:
    """Get the URL for a file in a GitLab repository using the v4 API

    Args:
        project_id:
            int, the GitLab project ID
        remote_path:
            str, the path to the file in the repository
        download_path:
            str or Path, the path to download the file to

    References:
        [1] https://docs.gitlab.com/ee/api/repository_files.html#get-raw-file-from-repository
    """
    # Format proper url
    epath = urllib.parse.quote_plus(remote_path)
    url = f"{PUBLIC_FILE_URL_BASE}/api/v4/projects/{project_id}/repository/files/{epath}/raw?lfs=true"

    # Download file
    urllib.request.urlretrieve(url, download_path)


def get_data_root_path() -> Optional[Path]:
    """Get the data path variable

    Returns:
        Path or None, if the env var is available returns None else returns the path
    """
    try:
        var = os.environ[ENV_VAR_STRIKE_DATA]
        return Path(var)
    except KeyError:
        return PATH_DEFAULT


def get_data_file_path(file_name: str, path: Optional[Union[str, Path]] = None) -> Path:
    """Get the full path to a data file

    Args:
        file_name:
            str, the name of the file to get the path for
        path:
            str or Path, the path to the data directory
    """
    if path is None:
        path = get_data_root_path()

    return Path(path) / file_name


def set_data_path(path: Union[str, Path]):
    """Set the data path variable

    Args:
        path:
            str or Path, the path to set the env var to

    Returns:
        None
    """
    # Coerce to full path
    if isinstance(path, Path):
        path = path.as_posix()

    # Set var
    os.environ[ENV_VAR_STRIKE_DATA] = path



def setup_sample_data(path: Union[str, Path] = None):
    """Download and extract the sample data to the given path.

    Args:
        path:
            str or Path, the path to download the data to
        data_url:
            str, the URL to download the data from

    Notes:
        TEST USAGE ONLY:
            This function is intended for use in testing only. It will download a set of
            sample data files to the given path. The data is not included in the repository
            and is only available from the given URL. The data is not versioned and may be
            updated or removed at any time. Further, downloading data to setup required
            data products is not scalable or sustainable for a production system.
    """
    # Determine target path
    if path is None:
        path = PATH_DEFAULT

    # Download the data file to a temporary directory
    with tempfile.TemporaryDirectory() as tempdir:
        path_tempdir = Path(tempdir)
        path_file = path_tempdir / "Strike.tar.gz"

        # Download the data file
        get_lfs_file(17143, PUBLIC_FILE_REMOTE_PATH, path_file)

        # Verify that target path exists
        path = Path(path)
        if not path.exists():
            path.mkdir(parents=True)

        # Extract all files from Strike.tar.gz to temp path
        with tarfile.open(path_file.as_posix()) as tar:
            tar.extractall(path=path_tempdir)

        # Copy all files to target location
        for f in REQUIRED_FILES:
            path_tmp_file = path_tempdir / "Strike" / f
            path_target_file = path / f
            # Use shutil to move file in case separate file servers
            shutil.move(path_tmp_file.as_posix(), path_target_file.as_posix())

        # Set the data path if not already set
        if get_data_root_path() is None:
            set_data_path(path)


def is_data_available(path: Optional[Union[str, Path]] = None) -> bool:
    """Check if the required data files are available

    Args:
    """
    if path is None:
        path = get_data_root_path()

    # Check for required files
    path = Path(path)
    return all([(path / f).exists() for f in REQUIRED_FILES])
