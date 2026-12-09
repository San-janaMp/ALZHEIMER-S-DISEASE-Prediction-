import gzip
import io
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config.config import TARGET_SHAPE
except Exception:
    TARGET_SHAPE = (96, 112, 96)


def parse_mri_filename(filename: str) -> tuple[str, str]:
    """Extract (PTID, VISCODE) from filenames like 'SYN_004_m24.nii.gz' or 'SYN_006_m24.nii'."""
    stem = re.sub(r"\.nii(\.gz)?$", "", filename.strip(), flags=re.IGNORECASE)
    if "_" in stem:
        ptid, viscode = stem.rsplit("_", 1)
        return ptid.strip(), viscode.strip().lower()
    return stem, "bl"


def load_nifti_image(file_obj_or_path) -> nib.Nifti1Image:
    """Load a .nii or .nii.gz NIfTI image in memory (avoids Windows temp-file lock errors)."""
    if isinstance(file_obj_or_path, (str, Path)):
        raw_bytes = Path(file_obj_or_path).read_bytes()
    else:
        raw_bytes = file_obj_or_path.getvalue()

    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)

    bio = io.BytesIO(raw_bytes)
    fh = nib.FileHolder(fileobj=bio)
    return nib.Nifti1Image.from_file_map({"header": fh, "image": fh})


def preprocess_mri_volume(
    img: nib.Nifti1Image, target_shape: tuple[int, int, int] = TARGET_SHAPE
) -> tuple[torch.Tensor, np.ndarray]:
    """Standardize orientation, normalize intensity, and resize to (1, 96, 112, 96)."""
    canonical_img = nib.as_closest_canonical(img)
    vol = np.asarray(canonical_img.get_fdata(dtype=np.float32))
    while vol.ndim > 3:
        vol = vol[..., 0]

    vol = np.nan_to_num(vol, nan=0.0, posinf=0.0, neginf=0.0)

    vmin, vmax = float(vol.min()), float(vol.max())
    disp = (vol - vmin) / (vmax - vmin + 1e-8)

    nonzero = vol > (vmin + 1e-6)
    if np.any(nonzero):
        mean_val = float(vol[nonzero].mean())
        std_val = float(vol[nonzero].std()) + 1e-8
        norm_vol = np.where(nonzero, (vol - mean_val) / std_val, 0.0).astype(np.float32)
    else:
        norm_vol = np.zeros_like(vol, dtype=np.float32)

    tensor_5d = torch.from_numpy(norm_vol)[None, None, ...]
    resized_model = F.interpolate(
        tensor_5d, size=target_shape, mode="trilinear", align_corners=False
    )[0]

    disp_5d = torch.from_numpy(disp.astype(np.float32))[None, None, ...]
    resized_disp = (
        F.interpolate(disp_5d, size=target_shape, mode="trilinear", align_corners=False)[
            0, 0
        ]
        .numpy()
        .astype(np.float32)
    )
    return resized_model, resized_disp


def render() -> None:
    st.warning("⚠️ DEMO DATA – NOT A REAL PATIENT OR CLINICAL PREDICTION.")
    st.title("Select Data Source")

    source_mode = st.radio(
        "Choose data source:",
        options=["Local CSV + 3D MRI Files", "Synthetic Demo Data"],
        index=0,
    )

    st.info(
        "Privacy Note: All clinical CSV and 3D NIfTI (.nii / .nii.gz) MRI files are loaded "
        "and processed strictly on your local machine. Nothing is uploaded externally."
    )

    if source_mode == "Synthetic Demo Data":
        demo_dir = PROJECT_ROOT / "data" / "synthetic_demo"
        demo_csv = demo_dir / "synthetic_clinical.csv"
        demo_mri_dir = demo_dir / "mri"

        if demo_csv.exists():
            df = pd.read_csv(demo_csv)
            st.session_state["clinical_df"] = df
            st.success(f"Loaded local synthetic clinical table: {len(df)} rows.")

            if demo_mri_dir.exists() and st.button(
                "Load Matching 3D MRI Scans from data/synthetic_demo/mri"
            ):
                mri_volumes = {}
                mri_display = {}
                nii_files = sorted(
                    list(demo_mri_dir.glob("*.nii.gz")) + list(demo_mri_dir.glob("*.nii"))
                )
                progress = st.progress(0.0)
                for idx, fpath in enumerate(nii_files):
                    ptid, vis = parse_mri_filename(fpath.name)
                    img = load_nifti_image(fpath)
                    tensor_vol, disp_vol = preprocess_mri_volume(img)
                    mri_volumes[(ptid, vis)] = tensor_vol
                    mri_display[(ptid, vis)] = disp_vol
                    progress.progress((idx + 1) / max(len(nii_files), 1))
                st.session_state["mri_volumes"] = mri_volumes
                st.session_state["mri_display"] = mri_display
                st.success(
                    f"Loaded and preprocessed {len(mri_volumes)} 3D NIfTI volumes (96×112×96)."
                )
        else:
            st.warning(
                "No files found in `data/synthetic_demo/`. Extract `synthetic_alzheimer_demo_dataset.zip` "
                "into `data/synthetic_demo/` or switch to **Local CSV + 3D MRI Files**."
            )
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("1. Upload Clinical CSV File")
            csv_file = st.file_uploader(
                "Upload clinical CSV file",
                type=["csv"],
                key="clinical_csv_uploader",
            )
            if csv_file is not None:
                df = pd.read_csv(csv_file)
                st.session_state["clinical_df"] = df
                st.success(
                    f"Loaded `{csv_file.name}` ({len(df)} visits, "
                    f"{df['PTID'].nunique() if 'PTID' in df.columns else '?'} patients)."
                )

        with col2:
            st.subheader("2. Upload 3D MRI Scans (.nii / .nii.gz)")
            mri_files = st.file_uploader(
                "Upload one or more 3D T1 NIfTI scans (named {PTID}_{VISCODE}.nii.gz)",
                type=["nii", "gz"],
                accept_multiple_files=True,
                key="mri_nifti_uploader",
            )
            if mri_files:
                valid_files = [
                    f for f in mri_files if f.name.lower().endswith((".nii", ".nii.gz"))
                ]
                if valid_files:
                    mri_volumes = st.session_state.get("mri_volumes", {})
                    mri_display = st.session_state.get("mri_display", {})
                    progress = st.progress(0.0)
                    for idx, fobj in enumerate(valid_files):
                        ptid, vis = parse_mri_filename(fobj.name)
                        img = load_nifti_image(fobj)
                        tensor_vol, disp_vol = preprocess_mri_volume(img)
                        mri_volumes[(ptid, vis)] = tensor_vol
                        mri_display[(ptid, vis)] = disp_vol
                        progress.progress((idx + 1) / len(valid_files))
                    st.session_state["mri_volumes"] = mri_volumes
                    st.session_state["mri_display"] = mri_display
                    st.success(
                        f"Preprocessed {len(valid_files)} 3D MRI scan(s) to shape {TARGET_SHAPE}."
                    )

    df = st.session_state.get("clinical_df")
    mri_volumes = st.session_state.get("mri_volumes", {})

    if df is not None:
        st.divider()
        st.subheader("Loaded Longitudinal Cohort & 3D MRI Alignment")
        preview_df = df.copy()
        if "PTID" in preview_df.columns and "VISCODE" in preview_df.columns:
            preview_df["3D_MRI_Loaded"] = [
                "✅ Yes (96×112×96)"
                if (str(r["PTID"]).strip(), str(r["VISCODE"]).strip().lower()) in mri_volumes
                else "⚠️ Clinical-only fallback"
                for _, r in preview_df.iterrows()
            ]
        st.dataframe(preview_df, use_container_width=True)
        st.caption(
            f"Active 3D MRI tensors in memory: {len(mri_volumes)} | "
            "Navigate to **Risk Prediction** in the sidebar to run live 3D CNN + 3D ViT inference and 3D Grad-CAM."
        )


show = render
main = render

if __name__ == "__main__":
    render()