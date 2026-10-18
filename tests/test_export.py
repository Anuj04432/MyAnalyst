"""
Unit and integration tests for multi-format export and processed storage.

Verifies in-memory serialization (CSV, Excel, JSON, Parquet, SQLite),
sandboxed per-user persistence, cross-user privacy, and UI panel rendering.
"""

import io
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from components.export_panel import render_export_panel
from utils.export_handler import (
    SUPPORTED_EXPORT_FORMATS,
    generate_export_filename,
    normalize_format,
    save_processed_dataset,
    serialize_dataframe,
)
from utils.file_handler import dataset_format
import utils.history as history_module
from utils.history import (
    get_file_path,
    get_history,
    get_user_processed,
    resolve_user_processed_dir,
    sanitize_filename,
)


class TestSerializeDataFrame(unittest.TestCase):
    """Test suite for in-memory serialization across all supported formats."""

    def setUp(self):
        self.df = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "name": ["Alice", "Bob", "Charlie", "David"],
            "score": [88.5, 92.0, 79.5, 95.0],
            "is_active": [True, False, True, True],
        })

    def test_serialize_csv(self):
        """Verify CSV serialization and round-trip parsing."""
        data, mime, ext = serialize_dataframe(self.df, "csv", include_index=False)
        self.assertEqual(ext, ".csv")
        self.assertEqual(mime, "text/csv")
        reloaded = pd.read_csv(io.BytesIO(data))
        self.assertEqual(reloaded.shape, (4, 4))
        self.assertEqual(reloaded["name"].tolist(), ["Alice", "Bob", "Charlie", "David"])

    def test_serialize_excel(self):
        """Verify Excel (.xlsx) serialization and round-trip parsing."""
        data, mime, ext = serialize_dataframe(self.df, "excel", include_index=False, table_name="Scores")
        self.assertEqual(ext, ".xlsx")
        self.assertEqual(mime, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        reloaded = pd.read_excel(io.BytesIO(data), sheet_name="Scores")
        self.assertEqual(reloaded.shape, (4, 4))
        self.assertEqual(reloaded["id"].tolist(), [1, 2, 3, 4])

    def test_serialize_json(self):
        """Verify JSON serialization and round-trip parsing."""
        data, mime, ext = serialize_dataframe(self.df, "json", include_index=False)
        self.assertEqual(ext, ".json")
        self.assertEqual(mime, "application/json")
        reloaded = pd.read_json(io.BytesIO(data))
        self.assertEqual(reloaded.shape, (4, 4))
        self.assertListEqual(sorted(reloaded["name"].tolist()), ["Alice", "Bob", "Charlie", "David"])

    def test_serialize_parquet(self):
        """Verify Parquet serialization and round-trip parsing."""
        data, mime, ext = serialize_dataframe(self.df, "parquet", include_index=False)
        self.assertEqual(ext, ".parquet")
        self.assertEqual(mime, "application/octet-stream")
        reloaded = pd.read_parquet(io.BytesIO(data))
        self.assertEqual(reloaded.shape, (4, 4))
        self.assertListEqual(reloaded["score"].tolist(), [88.5, 92.0, 79.5, 95.0])

    def test_serialize_sqlite(self):
        """Verify SQLite database serialization and SQL round-trip querying."""
        data, mime, ext = serialize_dataframe(self.df, "sqlite", include_index=False, table_name="test_table")
        self.assertEqual(ext, ".db")
        self.assertEqual(mime, "application/x-sqlite3")

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.write(data)
        tmp_path = tmp.name
        tmp.close()

        try:
            conn = sqlite3.connect(tmp_path)
            try:
                reloaded = pd.read_sql_query("SELECT * FROM test_table", conn)
            finally:
                conn.close()

            self.assertEqual(reloaded.shape, (4, 4))
            self.assertEqual(reloaded["name"].tolist(), ["Alice", "Bob", "Charlie", "David"])
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def test_serialize_with_index(self):
        """Verify including DataFrame index works as expected."""
        data, _, _ = serialize_dataframe(self.df, "csv", include_index=True)
        reloaded = pd.read_csv(io.BytesIO(data))
        self.assertEqual(reloaded.shape, (4, 5))

    def test_serialize_invalid_format(self):
        """Verify ValueError is raised on unsupported formats."""
        with self.assertRaises(ValueError):
            serialize_dataframe(self.df, "xml")

    def test_serialize_invalid_dataframe(self):
        """Verify ValueError is raised on invalid DataFrame input."""
        with self.assertRaises(ValueError):
            serialize_dataframe(None, "csv")


class TestSaveProcessedDataset(unittest.TestCase):
    """Test suite for sandboxed saving and multi-user privacy."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.temp_path = Path(self.temp_dir)
        self.mock_users_dir = self.temp_path / "users"
        self.mock_sample_dir = self.temp_path / "sample"
        self.mock_users_dir.mkdir(parents=True)
        self.mock_sample_dir.mkdir(parents=True)

        self.patcher_users = patch.object(history_module, "USERS_DIR", self.mock_users_dir)
        self.patcher_sample = patch.object(history_module, "SAMPLE_DIR", self.mock_sample_dir)
        self.patcher_users.start()
        self.patcher_sample.start()

        self.df = pd.DataFrame({"x": [10, 20], "y": [30, 40]})

    def tearDown(self):
        self.patcher_users.stop()
        self.patcher_sample.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_processed_sandboxed(self):
        """Verify saving creates file inside user's private processed directory."""
        saved_path, saved_name = save_processed_dataset(
            df=self.df,
            original_filename="survey.csv",
            username="alice",
            export_format="parquet",
        )
        self.assertTrue(saved_path.exists())
        self.assertTrue(saved_name.endswith(".parquet"))
        self.assertEqual(saved_path.parent, self.mock_users_dir / "alice" / "processed")

        # Verify file is listed in alice's processed and history
        alice_processed = get_user_processed("alice")
        self.assertIn(saved_name, alice_processed)

        alice_history = get_history("alice")
        self.assertIn(saved_name, alice_history)

        # Verify get_file_path resolves correctly
        resolved = get_file_path(saved_name, username="alice")
        self.assertEqual(resolved, saved_path)

    def test_cross_user_isolation_processed(self):
        """Verify Alice cannot see Bob's processed datasets."""
        _, alice_file = save_processed_dataset(
            df=self.df,
            original_filename="alice_raw.csv",
            username="alice",
            export_format="csv",
        )
        _, bob_file = save_processed_dataset(
            df=self.df,
            original_filename="bob_raw.csv",
            username="bob",
            export_format="csv",
        )

        alice_history = get_history("alice")
        self.assertIn(alice_file, alice_history)
        self.assertNotIn(bob_file, alice_history)

        bob_history = get_history("bob")
        self.assertIn(bob_file, bob_history)
        self.assertNotIn(alice_file, bob_history)

    def test_custom_filename_sanitization(self):
        """Verify path traversal in custom export names is blocked."""
        with self.assertRaises(ValueError):
            save_processed_dataset(
                df=self.df,
                original_filename="raw.csv",
                username="alice",
                custom_name="../../escape.csv",
            )


class TestExportPanelUI(unittest.TestCase):
    """Test suite for components/export_panel.py."""

    def setUp(self):
        self.df = pd.DataFrame({"col_a": [1, 2], "col_b": ["x", "y"]})

    @patch("streamlit.info")
    def test_render_export_panel_empty_or_none(self, mock_info):
        """Verify empty DataFrame renders informational guard."""
        render_export_panel(None)
        mock_info.assert_called_once()
        self.assertIn("No data available to export", mock_info.call_args[0][0])

        mock_info.reset_mock()
        render_export_panel(pd.DataFrame())
        mock_info.assert_called_once()

    @patch("streamlit.download_button")
    @patch("streamlit.button", return_value=False)
    @patch("streamlit.selectbox", return_value="CSV (.csv)")
    @patch("streamlit.checkbox", return_value=False)
    def test_render_export_panel_populated(self, mock_cb, mock_sb, mock_btn, mock_dl):
        """Verify populated DataFrame renders download button."""
        render_export_panel(self.df, original_filename="data.csv")
        mock_dl.assert_called_once()
        self.assertIn("data_cleaned", mock_dl.call_args[1]["file_name"])


class TestParquetIngestion(unittest.TestCase):
    """Verify utils/file_handler.py supports reading Parquet files."""

    def test_read_parquet_via_file_handler(self):
        df_orig = pd.DataFrame({"alpha": [100, 200], "beta": ["one", "two"]})
        buf = io.BytesIO()
        df_orig.to_parquet(buf, engine="pyarrow")
        buf.seek(0)

        loaded = dataset_format(buf, "test_file.parquet")
        self.assertEqual(loaded.shape, (2, 2))
        self.assertEqual(loaded["alpha"].tolist(), [100, 200])


if __name__ == "__main__":
    unittest.main()
