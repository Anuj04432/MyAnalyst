"""
Cleaned Dataset Export Panel Component.

Provides a modular Streamlit UI widget allowing users to serialize and export
cleaned/transformed datasets in multiple formats (CSV, Excel, JSON, Parquet, SQLite)
via direct browser download or sandboxed workspace storage.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import streamlit as st

from utils.auth import get_current_user
from utils.export_handler import (
    SUPPORTED_EXPORT_FORMATS,
    generate_export_filename,
    normalize_format,
    save_processed_dataset,
    serialize_dataframe,
)
from utils.helpers import format_bytes


def render_export_panel(
    df: Optional[pd.DataFrame] = None,
    original_filename: Optional[str] = None,
    current_user: Optional[str] = None,
    key_prefix: str = "export_panel",
) -> None:
    """
    Renders an interactive multi-format export panel for the cleaned dataset.

    Args:
        df: The active pandas DataFrame to export.
        original_filename: Base filename of the active dataset.
        current_user: Authenticated username for sandboxed persistence.
        key_prefix: Unique key prefix for Streamlit widgets.
    """
    if df is None or df.empty:
        st.info("ℹ️ **No data available to export.** Please load and prepare a dataset first.")
        return

    user = current_user or get_current_user()
    base_name = original_filename or "dataset"

    # Header / KPI Metrics of Cleaned Dataset
    total_cells = df.shape[0] * df.shape[1]
    null_cells = int(df.isna().sum().sum())
    null_pct = (null_cells / total_cells * 100.0) if total_cells > 0 else 0.0
    mem_bytes = int(df.memory_usage(deep=True).sum())

    st.markdown("##### 📤 Export Cleaned Dataset")
    st.caption(
        f"Ready to export: **{df.shape[0]:,}** rows × **{df.shape[1]}** columns | "
        f"Missing: **{null_pct:.1f}%** | Memory: **{format_bytes(mem_bytes)}**"
    )

    col_fmt, col_opts = st.columns([2, 2])

    with col_fmt:
        format_options = list(SUPPORTED_EXPORT_FORMATS.keys())
        format_labels = [SUPPORTED_EXPORT_FORMATS[k]["label"] for k in format_options]

        selected_label = st.selectbox(
            "Target Format",
            options=format_labels,
            index=0,
            key=f"{key_prefix}_format_select",
            help="Choose the file format to export your transformed data into.",
        )
        # Find corresponding key
        chosen_format = format_options[format_labels.index(selected_label)]

    with col_opts:
        include_index = st.checkbox(
            "Include DataFrame Row Index",
            value=False,
            key=f"{key_prefix}_include_index",
            help="If checked, the pandas row index will be included as an output column.",
        )

    # Optional customization settings
    ext = SUPPORTED_EXPORT_FORMATS[chosen_format]["extension"]
    default_name = generate_export_filename(base_name, chosen_format)

    with st.expander("⚙️ Advanced Export Options", expanded=False):
        c_name, c_table = st.columns([2, 2])
        with c_name:
            custom_filename = st.text_input(
                "Export Filename",
                value=default_name,
                key=f"{key_prefix}_filename_input",
                help="Customize the output filename.",
            )
        with c_table:
            table_name = st.text_input(
                "Table / Sheet Name",
                value="cleaned_data",
                key=f"{key_prefix}_table_input",
                help="Table name for SQLite databases or sheet name for Excel workbooks.",
            )

    # Safe fallback if input was cleared
    final_filename = (custom_filename.strip() if custom_filename else default_name)
    if not final_filename.lower().endswith(ext):
        final_filename = f"{final_filename}{ext}"

    # Generate in-memory serialized bytes
    try:
        file_bytes, mime_type, _ = serialize_dataframe(
            df=df,
            export_format=chosen_format,
            include_index=include_index,
            table_name=table_name or "cleaned_data",
        )
    except Exception as e:
        st.error(f"❌ Error preparing export: {e}")
        return

    # Dual Action Channels: Download vs Save to Sandboxed Workspace
    st.markdown("---")
    btn_col1, btn_col2 = st.columns([1, 1])

    with btn_col1:
        st.download_button(
            label=f"📥 Download {selected_label}",
            data=file_bytes,
            file_name=final_filename,
            mime=mime_type,
            key=f"{key_prefix}_dl_btn",
            use_container_width=True,
        )

    with btn_col2:
        if st.button(
            "📁 Save to Workspace Storage",
            key=f"{key_prefix}_save_workspace_btn",
            use_container_width=True,
            help="Saves the file to your private sandboxed storage so it can be reloaded in the sidebar anytime.",
        ):
            try:
                saved_path, saved_name = save_processed_dataset(
                    df=df,
                    original_filename=base_name,
                    username=user,
                    export_format=chosen_format,
                    include_index=include_index,
                    custom_name=final_filename,
                    table_name=table_name or "cleaned_data",
                )
                st.success(
                    f"✅ **Saved!** File `' {saved_name} '` is now stored in your workspace and accessible via the sidebar."
                )
            except Exception as ex:
                st.error(f"❌ Failed to save file to workspace: {ex}")
