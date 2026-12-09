import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.full_model import AlzheimerModel

try:
    from config.config import TARGET_SHAPE
except Exception:
    TARGET_SHAPE = (96, 112, 96)

CLASS_NAMES = ["CN", "MCI", "AD"]

CLINICAL_SPEC = [
    ("AGE", ["AGE", "age"], 73.5, 7.0),
    ("PTEDUCAT", ["PTEDUCAT", "education_years", "EDU"], 15.5, 3.0),
    ("MMSE", ["MMSE", "mmse"], 26.5, 3.5),
    ("APOE4", ["APOE4", "apoe4"], 0.6, 0.7),
    ("CDRSB", ["CDRSB", "cdrsb"], 2.0, 2.5),
    ("Hippocampus", ["Hippocampus", "hippocampus_volume"], 6600.0, 1100.0),
    ("Ventricles", ["Ventricles", "ventricle_volume"], 38000.0, 18000.0),
    ("WholeBrain", ["WholeBrain", "brain_volume"], 1010000.0, 105000.0),
]

VISIT_ORDER = {
    "sc": -1,
    "bl": 0,
    "m03": 3,
    "m06": 6,
    "m12": 12,
    "m18": 18,
    "m24": 24,
    "m36": 36,
    "m48": 48,
    "m60": 60,
}


def visit_sort_key(viscode: str) -> int:
    v = str(viscode).strip().lower()
    if v in VISIT_ORDER:
        return VISIT_ORDER[v]
    if v.startswith("m") and v[1:].isdigit():
        return int(v[1:])
    return 999


@st.cache_resource
def load_alzheimer_model() -> tuple[AlzheimerModel, str | None]:
    """Instantiate AlzheimerModel and load the best local checkpoint if available."""
    device = torch.device("cpu")
    model = AlzheimerModel()

    candidate_paths = [
        PROJECT_ROOT / "checkpoints" / "best_model.pth",
        PROJECT_ROOT / "models_saved" / "best_model.pth",
    ]
    for folder in [PROJECT_ROOT / "checkpoints", PROJECT_ROOT / "models_saved"]:
        if folder.exists():
            candidate_paths.extend(sorted(folder.glob("*.pth")))
            candidate_paths.extend(sorted(folder.glob("*.pt")))

    loaded_from = None
    for ckpt_path in candidate_paths:
        if ckpt_path.exists():
            try:
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                state_dict = (
                    ckpt["model_state_dict"]
                    if isinstance(ckpt, dict) and "model_state_dict" in ckpt
                    else ckpt
                )
                model.load_state_dict(state_dict, strict=False)
                loaded_from = str(ckpt_path.relative_to(PROJECT_ROOT))
                break
            except Exception:
                continue

    model.to(device)
    model.eval()
    return model, loaded_from


def get_active_clinical_df() -> pd.DataFrame | None:
    """Retrieve uploaded clinical_df from session_state, or fall back to local synthetic demo CSV."""
    df = st.session_state.get("clinical_df")
    if df is not None and not df.empty:
        return df

    for fallback_csv in [
        PROJECT_ROOT / "data" / "synthetic_demo" / "synthetic_clinical.csv",
        PROJECT_ROOT / "synthetic_clinical.csv",
    ]:
        if fallback_csv.exists():
            loaded = pd.read_csv(fallback_csv)
            st.session_state["clinical_df"] = loaded
            return loaded
    return None


def build_patient_tensors(
    patient_df: pd.DataFrame, mri_volumes: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], list[bool]]:
    """Build (1, T, 1, 96, 112, 96) MRI tensor and (1, T, 8) clinical tensor."""
    df_sorted = patient_df.copy()
    df_sorted["_order"] = df_sorted["VISCODE"].apply(visit_sort_key)
    df_sorted = df_sorted.sort_values("_order").reset_index(drop=True)

    visits = [str(v).strip() for v in df_sorted["VISCODE"].tolist()]
    ptid = str(df_sorted["PTID"].iloc[0]).strip()

    clin_rows = []
    mri_list = []
    has_real_mri = []

    for _, row in df_sorted.iterrows():
        feat_vec = []
        for _, aliases, default_mean, default_std in CLINICAL_SPEC:
            val = None
            for col in aliases:
                if col in df_sorted.columns and pd.notna(row[col]):
                    val = float(row[col])
                    break
            if val is None:
                val = default_mean
            feat_vec.append((val - default_mean) / default_std)
        clin_rows.append(feat_vec)

        vis_key = str(row["VISCODE"]).strip().lower()
        if (ptid, vis_key) in mri_volumes:
            mri_list.append(mri_volumes[(ptid, vis_key)])
            has_real_mri.append(True)
        else:
            mri_list.append(torch.zeros((1, *TARGET_SHAPE), dtype=torch.float32))
            has_real_mri.append(False)

    mri_seq = torch.stack(mri_list, dim=0).unsqueeze(0)
    clin_seq = torch.tensor(clin_rows, dtype=torch.float32).unsqueeze(0)

    dx_col = (
        "DX"
        if "DX" in df_sorted.columns
        else ("dx" if "dx" in df_sorted.columns else None)
    )
    prog_mask = torch.ones((1, len(visits)), dtype=torch.bool)
    if dx_col is not None:
        dx_vals = [str(x).strip().upper() for x in df_sorted[dx_col].tolist()]
        if dx_vals and dx_vals[0] == "MCI":
            converted = False
            for t, d in enumerate(dx_vals):
                if d == "AD":
                    converted = True
                if converted:
                    prog_mask[0, t] = False

    return mri_seq, clin_seq, prog_mask, visits, has_real_mri


def _normalize_logits_to_probs(logits: torch.Tensor, num_visits: int) -> np.ndarray:
    """Return probability array of shape (T, 3) regardless of whether logits are (1, T, 3) or (1, 3)."""
    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    if probs.ndim == 3:
        # Shape (B, T, 3) -> take batch 0 -> (T_out, 3)
        p = probs[0]
        if p.shape[0] == num_visits:
            return p
        # If single-step output (1, 3), broadcast/repeat cleanly across visits
        return np.repeat(p[:1], num_visits, axis=0)
    elif probs.ndim == 2:
        # Shape (B, 3) -> repeat across num_visits
        return np.repeat(probs[:1], num_visits, axis=0)
    return np.full((num_visits, 3), 1.0 / 3.0, dtype=np.float32)


def compute_3d_gradcam_and_attribution(
    model: AlzheimerModel,
    mri_seq: torch.Tensor,
    clin_seq: torch.Tensor,
    prog_mask: torch.Tensor,
    visit_idx: int,
    target_class_idx: int,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, str]:
    """Run live forward + backward pass for 3D Grad-CAM and SHAP/gradient attribution."""
    model.eval()
    model.zero_grad(set_to_none=True)

    if not getattr(model.mri_encoder, "_gradcam_registered", False):
        model.mri_encoder.register_gradcam_hooks()
        model.mri_encoder._gradcam_registered = True

    batch_size, num_visits = mri_seq.shape[0], mri_seq.shape[1]
    safe_visit_idx = min(max(visit_idx, 0), max(num_visits - 1, 0))
    pad_mask = torch.ones(
        (batch_size, num_visits), dtype=torch.bool, device=mri_seq.device
    )

    mri_in = mri_seq.clone().detach().requires_grad_(True)
    clin_in = clin_seq.clone().detach().requires_grad_(True)

    with torch.enable_grad():
        try:
            outputs = model(
                mri_in,
                clin_in,
                mask=pad_mask,
                progression_mask=prog_mask,
            )
        except TypeError:
            outputs = model(mri_in, clin_in, pad_mask)

        diag_logits = outputs["diagnosis_logits"]
        prog_logits = outputs["progression_logits"]

        diag_probs = _normalize_logits_to_probs(diag_logits, num_visits)
        prog_prob = float(torch.sigmoid(prog_logits.reshape(-1)[0]).detach().item())

        if diag_logits.ndim == 3:
            logit_t = min(safe_visit_idx, diag_logits.shape[1] - 1)
            score = diag_logits[0, logit_t, target_class_idx]
        else:
            score = diag_logits[0, target_class_idx]
        score.backward()

    acts, grads = model.mri_encoder.get_gradcam_data()
    if acts is not None and grads is not None:
        grad_map_idx = min(max(safe_visit_idx, 0), acts.shape[0] - 1)
        act_t = acts[grad_map_idx].detach()
        grad_t = grads[grad_map_idx].detach()
        weights = grad_t.mean(dim=(1, 2, 3), keepdim=True)
        cam_small = torch.relu((weights * act_t).sum(dim=0))
        cam_up = F.interpolate(
            cam_small[None, None, ...],
            size=TARGET_SHAPE,
            mode="trilinear",
            align_corners=False,
        )[0, 0]
        cam_np = cam_up.numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
    else:
        cam_np = np.zeros(TARGET_SHAPE, dtype=np.float32)

    attr_method = "Gradient × Input Attribution"
    if clin_in.grad is not None:
        attr_vals = (
            clin_in.grad[0, safe_visit_idx] * clin_in[0, safe_visit_idx]
        ).detach().numpy()
    else:
        attr_vals = np.zeros(len(CLINICAL_SPEC), dtype=np.float32)

    try:
        import shap

        with torch.no_grad():
            zero_mri = torch.zeros(
                (1, 1, *TARGET_SHAPE), dtype=torch.float32, device=mri_seq.device
            )
            mri_emb_single = model.mri_encoder(zero_mri).unsqueeze(1)
            mri_emb_seq = mri_emb_single.expand(1, num_visits, -1)

            def predict_fn(x_batch: np.ndarray) -> np.ndarray:
                m_samples = x_batch.shape[0]
                seq_rep = clin_seq.repeat(m_samples, 1, 1)
                seq_rep[:, safe_visit_idx, :] = torch.tensor(
                    x_batch, dtype=torch.float32
                )
                mri_rep = mri_emb_seq.repeat(m_samples, 1, 1)
                clin_emb = model.clinical_encoder(seq_rep)
                fused = model.cross_attention(mri_rep, clin_emb)
                pad_rep = torch.ones((m_samples, num_visits), dtype=torch.bool)
                temp_out = model.temporal_transformer(fused, mask=pad_rep)
                logits = model.diagnosis_head(temp_out)
                if logits.ndim == 3:
                    step_idx = min(safe_visit_idx, logits.shape[1] - 1)
                    step_logits = logits[:, step_idx, :]
                else:
                    step_logits = logits
                return torch.softmax(step_logits, dim=-1).numpy()

        bg = np.zeros((1, len(CLINICAL_SPEC)), dtype=np.float32)
        explainer = shap.KernelExplainer(predict_fn, bg)
        target_x = clin_seq[0, safe_visit_idx].detach().numpy().reshape(1, -1)
        sv = explainer.shap_values(target_x, nsamples=64, silent=True)
        if isinstance(sv, list):
            attr_vals = np.asarray(sv[target_class_idx])[0]
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                attr_vals = arr[0, :, target_class_idx]
            else:
                attr_vals = arr[0]
        attr_method = "SHAP (KernelExplainer, Cached Zero-MRI Embedding)"
    except Exception:
        pass

    return diag_probs, cam_np, prog_prob, attr_vals, attr_method


def plot_gradcam_ortho(
    underlay: np.ndarray,
    heatmap: np.ndarray,
    axial_idx: int,
    coronal_idx: int,
    sagittal_idx: int,
):
    """Render Axial, Coronal, and Sagittal MRI slices overlaid with 3D Grad-CAM."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor="#0e1117")
    slices = [
        (
            "Axial View (Z)",
            np.rot90(underlay[:, :, axial_idx]),
            np.rot90(heatmap[:, :, axial_idx]),
        ),
        (
            "Coronal View (Y)",
            np.rot90(underlay[:, coronal_idx, :]),
            np.rot90(heatmap[:, coronal_idx, :]),
        ),
        (
            "Sagittal View (X)",
            np.rot90(underlay[sagittal_idx, :, :]),
            np.rot90(heatmap[sagittal_idx, :, :]),
        ),
    ]
    for ax, (title, bg, hm) in zip(axes, slices):
        ax.imshow(bg, cmap="gray", vmin=0.0, vmax=1.0)
        im = ax.imshow(hm, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        ax.set_title(title, color="white", fontsize=11, fontweight="bold")
        ax.axis("off")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cbar.set_label("3D Grad-CAM Saliency", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
    return fig


def render() -> None:
    st.warning("⚠️ DEMO DATA – NOT A REAL PATIENT OR CLINICAL PREDICTION.")
    st.title("Risk Prediction & Explainability (3D Grad-CAM + SHAP)")

    df = get_active_clinical_df()
    mri_volumes = st.session_state.get("mri_volumes", {})
    mri_display = st.session_state.get("mri_display", {})

    if df is None or "PTID" not in df.columns:
        st.info(
            "No patient records found yet. Open **Upload Data** in the sidebar to load "
            "`synthetic_clinical.csv` and `.nii.gz` scans."
        )
        return

    model, ckpt_path = load_alzheimer_model()
    if ckpt_path:
        st.caption(
            f"Checkpoint: `{ckpt_path}` | Hybrid 3D CNN + 3D ViT + Bidirectional Cross-Attention + Causal Temporal Transformer"
        )
    else:
        st.caption(
            "Running live forward/backward pass with initialized model weights (no `.pth` file found in `checkpoints/`)."
        )

    patients = sorted(df["PTID"].astype(str).unique().tolist())
    col_sel1, col_sel2, col_sel3 = st.columns(3)

    with col_sel1:
        selected_ptid = st.selectbox("Select Patient (PTID)", patients, key="rp_ptid")

    patient_df = df[df["PTID"].astype(str) == selected_ptid].copy()
    mri_seq, clin_seq, prog_mask, visits, has_real_mri = build_patient_tensors(
        patient_df, mri_volumes
    )

    with col_sel2:
        selected_visit = st.selectbox(
            "Select Visit",
            options=visits,
            index=len(visits) - 1,
            key="rp_visit",
        )
    visit_idx = visits.index(selected_visit)

    with col_sel3:
        target_class_name = st.selectbox(
            "Target Stage (Grad-CAM & SHAP)",
            options=CLASS_NAMES,
            index=2,
            key="rp_target",
        )
    target_class_idx = CLASS_NAMES.index(target_class_name)

    diag_probs, cam_3d, prog_prob, attr_vals, attr_method = (
        compute_3d_gradcam_and_attribution(
            model, mri_seq, clin_seq, prog_mask, visit_idx, target_class_idx
        )
    )

    visit_probs = diag_probs[visit_idx]
    pred_stage = CLASS_NAMES[int(np.argmax(visit_probs))]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Predicted Stage ({selected_visit})",
        pred_stage,
        f"{visit_probs.max() * 100:.1f}% conf.",
    )
    m2.metric("MCI → AD Progression Risk", f"{prog_prob * 100:.1f}%")
    m3.metric(
        "MRI Input Status",
        "3D NIfTI Loaded" if has_real_mri[visit_idx] else "Zero-Padded Fallback",
    )
    if "DX" in patient_df.columns:
        gt_dx = str(
            patient_df.sort_values("VISCODE", key=lambda s: s.map(visit_sort_key))[
                "DX"
            ].iloc[visit_idx]
        )
        m4.metric("Ground-Truth Label (Demo)", gt_dx)

    st.subheader("Longitudinal Visit Probabilities (CN / MCI / AD)")
    traj_df = pd.DataFrame(
        {
            "Visit": visits,
            "3D MRI Attached": [
                "✅ Yes" if flag else "No" for flag in has_real_mri
            ],
            "P(CN)": np.round(diag_probs[:, 0], 4),
            "P(MCI)": np.round(diag_probs[:, 1], 4),
            "P(AD)": np.round(diag_probs[:, 2], 4),
            "Predicted Stage": [
                CLASS_NAMES[int(i)] for i in np.argmax(diag_probs, axis=1)
            ],
        }
    )
    st.dataframe(traj_df, use_container_width=True)

    st.subheader(
        f"3D Grad-CAM Brain Saliency — {selected_ptid} ({selected_visit}) → {target_class_name}"
    )
    vis_key = selected_visit.lower()
    if (selected_ptid, vis_key) in mri_display:
        underlay = mri_display[(selected_ptid, vis_key)]
    else:
        underlay = np.zeros(TARGET_SHAPE, dtype=np.float32)

    s1, s2, s3 = st.columns(3)
    axial_idx = s1.slider(
        "Axial Slice (Z)", 0, TARGET_SHAPE[2] - 1, TARGET_SHAPE[2] // 2, key="z_sl"
    )
    coronal_idx = s2.slider(
        "Coronal Slice (Y)", 0, TARGET_SHAPE[1] - 1, TARGET_SHAPE[1] // 2, key="y_sl"
    )
    sagittal_idx = s3.slider(
        "Sagittal Slice (X)", 0, TARGET_SHAPE[0] - 1, TARGET_SHAPE[0] // 2, key="x_sl"
    )

    fig_cam = plot_gradcam_ortho(
        underlay, cam_3d, axial_idx, coronal_idx, sagittal_idx
    )
    st.pyplot(fig_cam)
    plt.close(fig_cam)

    st.subheader(f"SHAP / Clinical Feature Attribution ({attr_method})")
    feat_names = [spec[0] for spec in CLINICAL_SPEC]
    attr_df = pd.DataFrame({"Feature": feat_names, "Attribution": attr_vals}).sort_values(
        "Attribution", key=np.abs, ascending=True
    )

    fig_shap, ax = plt.subplots(figsize=(8, 3.6))
    colors = ["#d9534f" if v > 0 else "#337ab7" for v in attr_df["Attribution"]]
    ax.barh(attr_df["Feature"], attr_df["Attribution"], color=colors)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlabel(f"Feature Attribution Toward {target_class_name}")
    ax.set_title("Clinical Biomarker Importance")
    plt.tight_layout()
    st.pyplot(fig_shap)
    plt.close(fig_shap)


show = render
main = render

if __name__ == "__main__":
    render()