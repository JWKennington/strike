"""Tests for strike.bin.config_pkgdata module"""

from __future__ import annotations

import sys
import tarfile
from pathlib import Path
from unittest import mock

import pytest
import strike.utilities.data as data_module
import yaml  # type: ignore[import]
from strike.bin.config_pkgdata import main, parse_args
from strike.utilities import data


class TestConfigPkgdataScript:
    """Test cases for config_pkgdata script"""

    def test_parse_args_set_with_path(self, monkeypatch):
        """Test parsing 'set' command with path"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "set", "--path", "/custom/path"])
            args = parse_args()
            assert args.command == "set"
            assert args.path == "/custom/path"
            assert args.setup is False
            assert args.system is False
            assert args.scope is None

    def test_parse_args_set_default(self, monkeypatch):
        """Test parsing 'set' command with no arguments"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "set"])
            args = parse_args()
            assert args.command == "set"
            assert args.path is None
            assert args.setup is False
            assert args.system is False

    def test_parse_args_set_with_setup(self, monkeypatch):
        """Test parsing 'set' command with --setup flag"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "set", "--setup"])
            args = parse_args()
            assert args.command == "set"
            assert args.path is None
            assert args.setup is True
            assert args.system is False
            assert args.scope is None

    def test_parse_args_set_with_scope(self, monkeypatch):
        """Test parsing 'set' command with --scope flag"""
        with monkeypatch.context() as m:
            m.setattr(
                sys,
                "argv",
                [
                    "strike-config",
                    "set",
                    "--path",
                    "/custom/path",
                    "--scope",
                    "my-scope",
                ],
            )
            args = parse_args()
            assert args.command == "set"
            assert args.path == "/custom/path"
            assert args.setup is False
            assert args.system is False
            assert args.scope == "my-scope"

    def test_parse_args_get(self, monkeypatch):
        """Test parsing 'get' command"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "get"])
            args = parse_args()
            assert args.command == "get"
            assert not hasattr(args, "path")
            assert not hasattr(args, "setup")
            assert args.system is False

    def test_parse_args_check(self, monkeypatch):
        """Test parsing 'check' command"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "check"])
            args = parse_args()
            assert args.command == "check"
            assert not hasattr(args, "path")
            assert not hasattr(args, "setup")
            assert args.system is False

    def test_parse_args_system_flag_before_command(self, monkeypatch):
        """Test parsing with --system flag before command"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "--system", "get"])
            args = parse_args()
            assert args.command == "get"
            assert args.system is True

    def test_main_set_calls_set_data_path(self, monkeypatch):
        """Test main() with 'set' calls data.set_data_path"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            mock_set = mock.Mock()
            m.setattr(data_mod, "set_data_path", mock_set)
            m.setattr(
                data_mod, "get_data_root_path", lambda scope=None, system=False: "/fake"
            )

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "set", "--path", "/fake"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_set.assert_called_once_with(path="/fake", scope=None, system=False)
                mock_print.assert_called_once_with("✓ data_dir set to /fake")
            finally:
                sys.argv = original_argv

    def test_main_set_setup_calls_setup_sample_data(self, monkeypatch):
        """Test main() with 'set --setup' calls data.setup_sample_data"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            mock_setup = mock.Mock()
            m.setattr(data_mod, "setup_sample_data", mock_setup)

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "set", "--setup"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_setup.assert_called_once_with(path=None, scope=None, system=False)
                mock_print.assert_called_once_with(
                    "✓ Sample data unpacked and config updated."
                )
            finally:
                sys.argv = original_argv

    def test_main_get_prints(self, monkeypatch):
        """Test main() with 'get' prints data.get_data_root_path"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            m.setattr(
                data_mod, "get_data_root_path", lambda scope=None, system=False: "/cur"
            )

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "get"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_print.assert_called_once_with("/cur")
            finally:
                sys.argv = original_argv

    def test_main_check_prints_ok(self, monkeypatch):
        """Test main() with 'check' prints OK when data is available"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            m.setattr(
                data_mod, "get_data_root_path", lambda scope=None, system=False: "/cur"
            )
            m.setattr(
                data_mod,
                "is_data_available",
                lambda path=None, scope=None, system=False: True,
            )

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "check"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_print.assert_called_once_with("OK: /cur")
            finally:
                sys.argv = original_argv

    def test_main_check_prints_missing(self, monkeypatch):
        """Test main() with 'check' prints MISSING FILES when data is missing"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            m.setattr(
                data_mod, "get_data_root_path", lambda scope=None, system=False: "/cur"
            )
            m.setattr(
                data_mod,
                "is_data_available",
                lambda path=None, scope=None, system=False: False,
            )

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "check"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_print.assert_called_once_with("MISSING FILES: /cur")
            finally:
                sys.argv = original_argv

    def test_main_system_flag(self, monkeypatch):
        """Test --system propagates system=True to data calls"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            mock_set = mock.Mock()
            mock_get = mock.Mock(return_value="/sys")
            m.setattr(data_mod, "set_data_path", mock_set)
            m.setattr(data_mod, "get_data_root_path", mock_get)
            m.setattr(data_mod, "setup_sample_data", mock.Mock())
            m.setattr(
                data_mod,
                "is_data_available",
                lambda path=None, scope=None, system=False: True,
            )

            original_argv = sys.argv.copy()
            try:
                # Test set
                sys.argv = ["strike-config", "--system", "set", "--path", "/sys"]
                with mock.patch("builtins.print"):
                    main()
                mock_set.assert_called_once_with(path="/sys", scope=None, system=True)

                # Test get
                sys.argv = ["strike-config", "--system", "get"]
                with mock.patch("builtins.print"):
                    main()
                mock_get.assert_called_with(scope=None, system=True)
            finally:
                sys.argv = original_argv

    def test_invalid_command_exits(self):
        """Unknown command should raise SystemExit"""
        original_argv = sys.argv.copy()
        sys.argv = ["strike-config", "foo"]
        try:
            with pytest.raises(SystemExit):
                parse_args()
        finally:
            sys.argv = original_argv

    def test_main_scope_create(self, monkeypatch):
        """Test main() with 'scope create' calls data.create_scope"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            mock_create = mock.Mock()
            m.setattr(data_mod, "create_scope", mock_create)

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "scope", "create", "my-scope", "/path/to/data"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_create.assert_called_once_with(
                    "my-scope", "/path/to/data", system=False
                )
                mock_print.assert_called_once_with(
                    "✓ Created scope 'my-scope' with data_dir: /path/to/data"
                )
            finally:
                sys.argv = original_argv

    def test_main_scope_delete(self, monkeypatch):
        """Test main() with 'scope delete' calls data.delete_scope"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            mock_delete = mock.Mock()
            m.setattr(data_mod, "delete_scope", mock_delete)

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "scope", "delete", "my-scope"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_delete.assert_called_once_with("my-scope", system=False)
                mock_print.assert_called_once_with("✓ Deleted scope 'my-scope'")
            finally:
                sys.argv = original_argv

    def test_main_scope_list(self, monkeypatch):
        """Test main() with 'scope list' calls data.list_scopes"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            scopes = {
                "default": "scope1",
                "scope1": {"data_dir": "/path/1"},
                "scope2": {"data_dir": "/path/2"},
            }
            m.setattr(data_mod, "list_scopes", lambda system=False: scopes)

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "scope", "list"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                # Check the output contains the scope names and paths
                assert any(
                    "scope1" in call[0][0] and "/path/1" in call[0][0]
                    for call in mock_print.call_args_list
                )
                assert any(
                    "scope2" in call[0][0] and "/path/2" in call[0][0]
                    for call in mock_print.call_args_list
                )
            finally:
                sys.argv = original_argv

    def test_main_scope_get_default(self, monkeypatch):
        """Test main() with 'scope get-default' calls data.get_default_scope"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            m.setattr(data_mod, "get_default_scope", lambda system=False: "scope1")

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "scope", "get-default"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_print.assert_called_once_with("Default scope: scope1")
            finally:
                sys.argv = original_argv

    def test_main_scope_set_default(self, monkeypatch):
        """Test main() with 'scope set-default' calls data.set_default_scope"""
        from strike.utilities import data as data_mod

        with monkeypatch.context() as m:
            mock_set_default = mock.Mock()
            m.setattr(data_mod, "set_default_scope", mock_set_default)

            original_argv = sys.argv.copy()
            sys.argv = ["strike-config", "scope", "set-default", "my-scope"]
            try:
                with mock.patch("builtins.print") as mock_print:
                    main()

                mock_set_default.assert_called_once_with("my-scope", system=False)
                mock_print.assert_called_once_with("✓ Set default scope to 'my-scope'")
            finally:
                sys.argv = original_argv

    def test_no_command_exits(self):
        """Missing command should raise SystemExit"""
        original_argv = sys.argv.copy()
        sys.argv = ["strike-config"]
        try:
            with pytest.raises(SystemExit):
                parse_args()
        finally:
            sys.argv = original_argv

    def test_parse_args_scope_create(self, monkeypatch):
        """Test parsing 'scope create' command"""
        with monkeypatch.context() as m:
            m.setattr(
                sys,
                "argv",
                ["strike-config", "scope", "create", "my-scope", "/path/to/data"],
            )
            args = parse_args()
            assert args.command == "scope"
            assert args.scope_command == "create"
            assert args.name == "my-scope"
            assert args.path == "/path/to/data"
            assert args.system is False

    def test_parse_args_scope_delete(self, monkeypatch):
        """Test parsing 'scope delete' command"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "scope", "delete", "my-scope"])
            args = parse_args()
            assert args.command == "scope"
            assert args.scope_command == "delete"
            assert args.name == "my-scope"
            assert args.system is False

    def test_parse_args_scope_list(self, monkeypatch):
        """Test parsing 'scope list' command"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "scope", "list"])
            args = parse_args()
            assert args.command == "scope"
            assert args.scope_command == "list"
            assert args.json is False
            assert args.system is False

    def test_parse_args_scope_get_default(self, monkeypatch):
        """Test parsing 'scope get-default' command"""
        with monkeypatch.context() as m:
            m.setattr(sys, "argv", ["strike-config", "scope", "get-default"])
            args = parse_args()
            assert args.command == "scope"
            assert args.scope_command == "get-default"
            assert args.system is False

    def test_parse_args_scope_set_default(self, monkeypatch):
        """Test parsing 'scope set-default' command"""
        with monkeypatch.context() as m:
            m.setattr(
                sys, "argv", ["strike-config", "scope", "set-default", "my-scope"]
            )
            args = parse_args()
            assert args.command == "scope"
            assert args.scope_command == "set-default"
            assert args.name == "my-scope"
            assert args.system is False


SCRIPT = Path(__file__).parent.parent / "src" / "strike" / "bin" / "config_pkgdata.py"


class TestConfigPkgdataData:
    """Tests for the actual data downloading and setup functions"""

    @pytest.fixture(autouse=True)
    def isolate_platformdirs(self, monkeypatch, tmp_path):
        """
        Redirect user_config_dir, site_config_dir, and user_data_dir
        into our tmp_path so nothing touches the real filesystem.
        """
        # synthetic base dirs
        user_cfg_base = tmp_path / "user_config"
        site_cfg_base = tmp_path / "site_config"

        # patch config.py’s imported functions
        monkeypatch.setattr(
            data_module, "user_config_dir", lambda name: str(user_cfg_base)
        )
        monkeypatch.setattr(
            data_module, "site_config_dir", lambda name: str(site_cfg_base)
        )

        # patch data.py’s user_data_dir *only for PATH_DEFAULT if needed*
        # but since we always pass --path in tests, we don't rely on PATH_DEFAULT
        yield

    def run_cli(self, args, monkeypatch):
        """
        Invoke the CLI entry-point in-process with a fresh PYTHONPATH
        so it picks up our src/strike package.
        """
        # ensure we load from local src/
        project_root = Path(__file__).parent.parent
        src_path = project_root / "src"
        monkeypatch.setenv("PYTHONPATH", str(src_path))
        # ensure no stray override
        monkeypatch.delenv(data_module.ENV_OVERRIDE, raising=False)

        # hack sys.argv and run
        old_argv = sys.argv[:]
        sys.argv[:] = ["strike-config"] + list(args)
        try:
            import runpy

            runpy.run_path(str(SCRIPT), run_name="__main__")
        finally:
            sys.argv[:] = old_argv

    def test_user_set_and_get(self, tmp_path, monkeypatch, capsys):
        # 1) user set
        user_data_dir = tmp_path / "u_data"
        self.run_cli(["set", "--path", str(user_data_dir)], monkeypatch)

        # config should live under user-config path
        cfg_file = data_module._config_file_path(system=False)
        assert cfg_file.exists(), "User config file was not created"

        # Load the config and check that the data_dir is set correctly
        # This works with both legacy format and scoped format
        cfg = yaml.safe_load(cfg_file.read_text())
        if "paths" in cfg:
            # Legacy format
            assert cfg["paths"]["data_dir"] == str(user_data_dir)
        else:
            # Scoped format
            assert "scopes" in cfg, "Neither paths nor scopes found in config"
            default_scope = cfg["scopes"].get("default", "test")
            assert cfg["scopes"][default_scope]["data_dir"] == str(user_data_dir)

        # 2) user get
        self.run_cli(["get"], monkeypatch)
        out, _ = capsys.readouterr()
        assert out.strip() == ("✓ data_dir set to " f"{user_data_dir}\n{user_data_dir}")

    def test_system_set_and_get(self, tmp_path, monkeypatch, capsys):
        # 1) system set
        sys_data_dir = tmp_path / "s_data"
        self.run_cli(["--system", "set", "--path", str(sys_data_dir)], monkeypatch)

        # config should live under site-config path
        cfg_file = data_module._config_file_path(system=True)
        assert cfg_file.exists(), "System config file was not created"

        # Load the config and check that the data_dir is set correctly
        # This works with both legacy format and scoped format
        cfg = yaml.safe_load(cfg_file.read_text())
        if "paths" in cfg:
            # Legacy format
            assert cfg["paths"]["data_dir"] == str(sys_data_dir)
        else:
            # Scoped format
            assert "scopes" in cfg, "Neither paths nor scopes found in config"
            default_scope = cfg["scopes"].get("default", "test")
            assert cfg["scopes"][default_scope]["data_dir"] == str(sys_data_dir)

        # 2) system get
        self.run_cli(["--system", "get"], monkeypatch)
        out, _ = capsys.readouterr()
        assert out.strip() == ("✓ data_dir set to " f"{sys_data_dir}\n{sys_data_dir}")

    def test_user_then_system_workflow(self, tmp_path, monkeypatch, capsys):
        """
        First set user-scope, then override with system-scope;
        ensure get/--system get honor the correct file.
        """
        user_data_dir = tmp_path / "u_data"
        sys_data_dir = tmp_path / "s_data"

        # set user
        self.run_cli(["set", "--path", str(user_data_dir)], monkeypatch)
        # set system
        self.run_cli(["--system", "set", "--path", str(sys_data_dir)], monkeypatch)

        # get default (user)
        self.run_cli(["get"], monkeypatch)
        out, _ = capsys.readouterr()
        assert out.strip() == (
            "✓ data_dir set to "
            f"{user_data_dir}\n"
            "✓ data_dir set to "
            f"{sys_data_dir}\n{user_data_dir}"
        )

        # get system
        self.run_cli(["--system", "get"], monkeypatch)
        out, _ = capsys.readouterr()
        assert out.strip() == str(sys_data_dir)

    def test_setup_download_user(self, tmp_path, monkeypatch):
        # fake LFS download: build a tar.gz with all REQUIRED_FILES
        def fake_lfs(pid, rp, download_path):
            download_path = Path(download_path)
            strike_dir = download_path.parent / "Strike"
            strike_dir.mkdir()
            for fname in data_module.REQUIRED_FILES:
                (strike_dir / fname).write_text("dummy")
            with tarfile.open(download_path, "w:gz") as tar:
                for fname in data_module.REQUIRED_FILES:
                    tar.add(strike_dir / fname, arcname=f"Strike/{fname}")

        monkeypatch.setattr(data_module, "get_lfs_file", fake_lfs)

        user_data_dir = tmp_path / "u_dl"
        self.run_cli(["set", "--path", str(user_data_dir), "--setup"], monkeypatch)

        # all files extracted
        for fname in data_module.REQUIRED_FILES:
            assert (user_data_dir / fname).exists()

        # config updated
        cfg_file = data_module._config_file_path(system=False)
        cfg = yaml.safe_load(cfg_file.read_text())
        if "paths" in cfg:
            # Legacy format
            assert cfg["paths"]["data_dir"] == str(user_data_dir)
        else:
            # Scoped format
            assert "scopes" in cfg, "Neither paths nor scopes found in config"
            default_scope = cfg["scopes"].get("default", "test")
            assert cfg["scopes"][default_scope]["data_dir"] == str(user_data_dir)

    def test_setup_download_system(self, tmp_path, monkeypatch):
        # same fake download
        def fake_lfs(pid, rp, download_path):
            download_path = Path(download_path)
            strike_dir = download_path.parent / "Strike"
            strike_dir.mkdir()
            for fname in data_module.REQUIRED_FILES:
                (strike_dir / fname).write_text("dummy")
            with tarfile.open(download_path, "w:gz") as tar:
                for fname in data_module.REQUIRED_FILES:
                    tar.add(strike_dir / fname, arcname=f"Strike/{fname}")

        monkeypatch.setattr(data_module, "get_lfs_file", fake_lfs)

        sys_data_dir = tmp_path / "s_dl"
        self.run_cli(
            ["--system", "set", "--path", str(sys_data_dir), "--setup"], monkeypatch
        )

        # all files extracted
        for fname in data_module.REQUIRED_FILES:
            assert (sys_data_dir / fname).exists()

        # system config updated
        cfg_file = data_module._config_file_path(system=True)
        cfg = yaml.safe_load(cfg_file.read_text())
        if "paths" in cfg:
            # Legacy format
            assert cfg["paths"]["data_dir"] == str(sys_data_dir)
        else:
            # Scoped format
            assert "scopes" in cfg, "Neither paths nor scopes found in config"
            default_scope = cfg["scopes"].get("default", "test")
            assert cfg["scopes"][default_scope]["data_dir"] == str(sys_data_dir)


class TestDataScopes:
    """Tests for data scopes functionality"""

    def test_create_scope(self, monkeypatch, tmp_path):
        """Test creating a new scope"""
        # Mock load_config and save_config
        with monkeypatch.context() as m:
            config = {}
            m.setattr(data, "load_config", lambda system=False: config)
            m.setattr(data, "save_config", lambda cfg, system=False: None)

            # Create a scope
            data_dir = tmp_path / "scope1"
            data.create_scope("scope1", data_dir)

            # Check the config was updated correctly
            assert "scopes" in config
            assert config["scopes"]["scope1"] == {"data_dir": str(data_dir)}
            assert config["scopes"]["default"] == "scope1"

    def test_create_duplicate_scope(self, monkeypatch, tmp_path):
        """Test creating a scope that already exists raises ValueError"""
        # Mock load_config to return a config with a scope already defined
        with monkeypatch.context() as m:
            config = {"scopes": {"scope1": {"data_dir": "/existing/path"}}}
            m.setattr(data, "load_config", lambda system=False: config)

            # Try to create a scope with the same name
            with pytest.raises(ValueError, match="Scope 'scope1' already exists"):
                data.create_scope("scope1", tmp_path / "scope1")

    def test_delete_scope(self, monkeypatch):
        """Test deleting a scope"""
        # Mock load_config and save_config
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope2",
                    "scope1": {"data_dir": "/path/to/scope1"},
                    "scope2": {"data_dir": "/path/to/scope2"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)
            m.setattr(data, "save_config", lambda cfg, system=False: None)

            # Delete a scope
            data.delete_scope("scope1")

            # Check the config was updated correctly
            assert "scope1" not in config["scopes"]
            assert "scope2" in config["scopes"]
            assert config["scopes"]["default"] == "scope2"

    def test_delete_default_scope(self, monkeypatch):
        """Test deleting the default scope raises ValueError"""
        # Mock load_config to return a config with a default scope
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope1",
                    "scope1": {"data_dir": "/path/to/scope1"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)

            # Try to delete the default scope
            with pytest.raises(ValueError, match="Cannot delete default scope"):
                data.delete_scope("scope1")

    def test_list_scopes(self, monkeypatch):
        """Test listing scopes"""
        # Mock load_config
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope1",
                    "scope1": {"data_dir": "/path/to/scope1"},
                    "scope2": {"data_dir": "/path/to/scope2"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)

            # List scopes
            scopes = data.list_scopes()

            # Check the returned scopes
            assert scopes == config["scopes"]

    def test_get_default_scope(self, monkeypatch):
        """Test getting the default scope"""
        # Mock load_config
        with monkeypatch.context() as m:
            config = {"scopes": {"default": "scope1"}}
            m.setattr(data, "load_config", lambda system=False: config)

            # Get default scope
            default_scope = data.get_default_scope()

            # Check the returned default scope
            assert default_scope == "scope1"

    def test_set_default_scope(self, monkeypatch):
        """Test setting the default scope"""
        # Mock load_config and save_config
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope1",
                    "scope1": {"data_dir": "/path/to/scope1"},
                    "scope2": {"data_dir": "/path/to/scope2"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)
            m.setattr(data, "save_config", lambda cfg, system=False: None)

            # Set default scope
            data.set_default_scope("scope2")

            # Check the config was updated correctly
            assert config["scopes"]["default"] == "scope2"

    def test_set_nonexistent_default_scope(self, monkeypatch):
        """Test setting a non-existent scope as default raises ValueError"""
        # Mock load_config
        with monkeypatch.context() as m:
            config = {"scopes": {"default": "scope1", "scope1": {"data_dir": "/path"}}}
            m.setattr(data, "load_config", lambda system=False: config)

            # Try to set a non-existent scope as default
            with pytest.raises(ValueError, match="not found in configuration"):
                data.set_default_scope("nonexistent")

    def test_get_scope_data_dir_with_default(self, monkeypatch):
        """Test getting data directory using the default scope"""
        # Mock load_config
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope1",
                    "scope1": {"data_dir": "/path/to/scope1"},
                    "scope2": {"data_dir": "/path/to/scope2"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)

            # Get data directory without specifying scope
            data_dir = data.get_scope_data_dir()

            # Check the returned data directory
            assert data_dir == "/path/to/scope1"

    def test_get_scope_data_dir_with_explicit_scope(self, monkeypatch):
        """Test getting data directory using an explicit scope"""
        # Mock load_config
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope1",
                    "scope1": {"data_dir": "/path/to/scope1"},
                    "scope2": {"data_dir": "/path/to/scope2"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)

            # Get data directory for specific scope
            data_dir = data.get_scope_data_dir(scope="scope2")

            # Check the returned data directory
            assert data_dir == "/path/to/scope2"

    def test_get_scope_data_dir_with_nonexistent_scope(self, monkeypatch):
        """Test getting data directory for a non-existent scope raises ValueError"""
        # Mock load_config
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope1",
                    "scope1": {"data_dir": "/path/to/scope1"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)

            # Try to get data directory for a non-existent scope
            with pytest.raises(ValueError, match="not found in configuration"):
                data.get_scope_data_dir(scope="nonexistent")

    def test_set_data_path_with_scope(self, monkeypatch):
        """Test setting data directory for a specific scope"""
        # Mock load_config and save_config
        with monkeypatch.context() as m:
            config = {
                "scopes": {
                    "default": "scope1",
                    "scope1": {"data_dir": "/path/to/scope1"},
                }
            }
            m.setattr(data, "load_config", lambda system=False: config)
            m.setattr(data, "save_config", lambda cfg, system=False: None)

            # Set data directory for a specific scope
            data.set_data_path("/new/path", scope="scope1")

            # Check the config was updated correctly
            assert config["scopes"]["scope1"]["data_dir"] == "/new/path"

    def test_set_data_path_new_scope(self, monkeypatch):
        """Test setting data directory creates a new scope if it doesn't exist"""
        # Mock load_config and save_config
        with monkeypatch.context() as m:
            config = {"scopes": {"default": "scope1", "scope1": {"data_dir": "/path"}}}
            m.setattr(data, "load_config", lambda system=False: config)
            m.setattr(data, "save_config", lambda cfg, system=False: None)

            # Set data directory for a new scope
            data.set_data_path("/new/path", scope="new-scope")

            # Check the config was updated correctly
            assert "new-scope" in config["scopes"]
            assert config["scopes"]["new-scope"]["data_dir"] == "/new/path"

    def test_set_data_path_migrate_legacy(self, monkeypatch):
        """Test setting data path migrates legacy config to scopes"""
        # Mock load_config and save_config
        with monkeypatch.context() as m:
            config = {"paths": {"data_dir": "/legacy/path"}}
            m.setattr(data, "load_config", lambda system=False: config)
            m.setattr(data, "save_config", lambda cfg, system=False: None)

            # Set data directory without specifying scope
            data.set_data_path("/new/path")

            # Check the config was migrated correctly
            assert "scopes" in config
            assert "default" in config["scopes"]
            assert config["scopes"]["default"] == "test"
            assert "test" in config["scopes"]
            assert config["scopes"]["test"]["data_dir"] == "/new/path"
            assert "paths" not in config or "data_dir" not in config["paths"]

    def test_setup_sample_data_with_scope(self, monkeypatch, tmp_path):
        """Test setting up sample data for a specific scope"""
        # Mock functions to avoid actual file operations
        with monkeypatch.context() as m:
            m.setattr(data, "get_lfs_file", lambda *args, **kwargs: None)
            m.setattr(data, "is_data_available", lambda *args, **kwargs: True)
            mock_set_data_path = mock.Mock()
            m.setattr(data, "set_data_path", mock_set_data_path)

            # Setup sample data for a specific scope
            data.setup_sample_data(path=tmp_path, scope="test-scope")

            # Check set_data_path was called correctly
            mock_set_data_path.assert_called_once_with(
                tmp_path, scope="test-scope", system=False
            )
