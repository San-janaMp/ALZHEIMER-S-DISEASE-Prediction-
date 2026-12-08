# =============================================================================
# dataset.py — PyTorch Dataset for Multimodal Longitudinal Alzheimer's Data
# =============================================================================
# Each sample represents ONE PATIENT across all their visits, with both
# MRI volumes and clinical features padded/masked to a fixed sequence length.
# MRI tensors are loaded lazily from disk for memory efficiency.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from config.config import (
    CLINICAL_FEATURES,
    DATE_COL,
    DEVICE,
    DIAGNOSIS_COL,
    DIAGNOSIS_LABELS,
    MAX_VISITS,
    MRI_TARGET_SIZE,
    PATIENT_ID_COL,
    PROGRESSION_HORIZON_MONTHS,
    VISIT_COL,
    VISIT_TO_MONTHS,
)

logger = logging.getLogger(__name__)


class AlzheimerDataset(Dataset):
    """Multimodal longitudinal dataset for Alzheimer's Disease prediction.

    Each sample is **one patient** (not one visit), containing every visit's
    MRI tensor and clinical feature vector, padded to ``max_visits``.

    Returns
    -------
    dict with the following keys:

    * ``mri``          – ``(max_visits, 1, H, W, D)`` float32 tensor
    * ``clinical``     – ``(max_visits, num_features)`` float32 tensor
    * ``diagnosis``    – ``(max_visits,)`` long tensor  (class indices)
    * ``progression``  – scalar long tensor (0/1 for MCI patients, −1 otherwise)
    * ``mask``         – ``(max_visits,)`` bool tensor (True = real visit)
    * ``patient_id``   – str
    * ``num_visits``   – int (actual number of visits before padding)

    Parameters
    ----------
    clinical_df : pd.DataFrame
        Clinical data with at least the columns specified in
        :pydata:`config.config.CLINICAL_FEATURES` plus grouping columns
        (``PTID``, ``VISCODE``, ``EXAMDATE``, ``DX``).
    mri_dir : str | Path
        Directory containing preprocessed MRI tensors saved as
        ``{PTID}_{VISCODE}.pt`` files, each of shape ``(1, H, W, D)``.
    max_visits : int, optional
        Maximum number of visits to retain per patient.  Defaults to
        :pydata:`config.config.MAX_VISITS`.
    transform : callable, optional
        Optional transform applied to each MRI tensor after loading.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        clinical_df: pd.DataFrame,
        mri_dir: str | Path,
        max_visits: int = MAX_VISITS,
        transform: Any | None = None,
    ) -> None:
        super().__init__()
        self.mri_dir = Path(mri_dir)
        self.max_visits = max_visits
        self.transform = transform
        self.num_features = len(CLINICAL_FEATURES)

        # ---- group by patient, sort visits chronologically ----
        self.patients: list[dict[str, Any]] = []
        self._prepare_patients(clinical_df)

        logger.info(
            "AlzheimerDataset initialised: %d patients, max_visits=%d",
            len(self.patients),
            self.max_visits,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sort_visits(self, group: pd.DataFrame) -> pd.DataFrame:
        """Sort a patient's visits chronologically.

        Tries ``DATE_COL`` first; falls back to ``VISIT_TO_MONTHS`` mapping
        of ``VISIT_COL`` if dates are unavailable or unparseable.
        """
        if DATE_COL in group.columns:
            try:
                group = group.assign(
                    _sort_date=pd.to_datetime(group[DATE_COL], errors="coerce")
                )
                if group["_sort_date"].notna().any():
                    return group.sort_values("_sort_date").drop(columns=["_sort_date"])
            except Exception:  # noqa: BLE001
                pass

        # Fallback: use VISCODE → months mapping
        group = group.assign(
            _sort_month=group[VISIT_COL].map(VISIT_TO_MONTHS).fillna(999)
        )
        return group.sort_values("_sort_month").drop(columns=["_sort_month"])

    def _compute_progression_label(self, visits: pd.DataFrame) -> int:
        """Determine MCI→AD progression label for a patient.

        Returns
        -------
        int
            * ``1``  if the patient starts as MCI and later converts to AD
              within ``PROGRESSION_HORIZON_MONTHS``.
            * ``0``  if the patient starts as MCI and does **not** convert.
            * ``-1`` for patients whose baseline diagnosis is not MCI.
        """
        diagnoses = visits[DIAGNOSIS_COL].tolist()
        viscodes = visits[VISIT_COL].tolist()

        # Only applicable to patients with baseline MCI
        if len(diagnoses) == 0 or diagnoses[0] != "MCI":
            return -1

        for dx, vc in zip(diagnoses[1:], viscodes[1:]):
            months = VISIT_TO_MONTHS.get(vc, None)
            if dx == "AD":
                if months is not None and months <= PROGRESSION_HORIZON_MONTHS:
                    return 1  # Converted within horizon
                elif months is None:
                    # Unknown timing — conservatively mark as converted
                    return 1
        return 0  # MCI patient, no conversion within horizon

    def _prepare_patients(self, df: pd.DataFrame) -> None:
        """Group the DataFrame by patient and store metadata for lazy loading."""
        required_cols = {PATIENT_ID_COL, VISIT_COL, DIAGNOSIS_COL}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"Clinical DataFrame is missing required columns: {missing}"
            )

        grouped = df.groupby(PATIENT_ID_COL)

        for ptid, group in grouped:
            group = self._sort_visits(group.copy())

            # Truncate to max_visits (keep the first max_visits visits)
            group = group.head(self.max_visits)

            num_visits = len(group)

            # Extract clinical features (fill NaN with 0)
            clinical_values = (
                group[CLINICAL_FEATURES]
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0.0)
                .values
                .tolist()
            )

            # Extract diagnosis labels (map strings → ints)
            diagnosis_values = [
                DIAGNOSIS_LABELS.get(dx, 0) for dx in group[DIAGNOSIS_COL].tolist()
            ]

            # Visit codes (for MRI filename construction)
            visit_codes = group[VISIT_COL].tolist()

            # Progression label
            progression = self._compute_progression_label(group)

            self.patients.append(
                {
                    "ptid": str(ptid),
                    "num_visits": num_visits,
                    "visit_codes": visit_codes,
                    "clinical": clinical_values,
                    "diagnosis": diagnosis_values,
                    "progression": progression,
                }
            )

    def _load_mri(self, ptid: str, viscode: str) -> torch.Tensor:
        """Load a single MRI tensor from disk.

        Parameters
        ----------
        ptid : str
            Patient identifier.
        viscode : str
            Visit code (e.g. ``"bl"``, ``"m06"``).

        Returns
        -------
        torch.Tensor
            MRI volume of shape ``(1, H, W, D)`` or a zero tensor if the
            file is missing.
        """
        filename = f"{ptid}_{viscode}.pt"
        filepath = self.mri_dir / filename

        if filepath.is_file():
            try:
                tensor = torch.load(filepath, map_location="cpu", weights_only=True)
                if self.transform is not None:
                    tensor = self.transform(tensor)
                return tensor.float()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to load MRI %s: %s — using zero tensor", filepath, exc
                )

        # Return zero tensor when file is missing or unreadable
        return torch.zeros(1, *MRI_TARGET_SIZE, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of patients in the dataset."""
        return len(self.patients)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return a single patient sample with all visits padded.

        Parameters
        ----------
        idx : int
            Index of the patient in the dataset.

        Returns
        -------
        dict
            Keys: ``mri``, ``clinical``, ``diagnosis``, ``progression``,
            ``mask``, ``patient_id``, ``num_visits``.
        """
        patient = self.patients[idx]
        ptid: str = patient["ptid"]
        num_visits: int = patient["num_visits"]

        # ---- MRI tensors: lazily load from disk ----
        mri_list: list[torch.Tensor] = []
        mri_valid: list[bool] = []

        for vc in patient["visit_codes"]:
            filepath = self.mri_dir / f"{ptid}_{vc}.pt"
            mri_tensor = self._load_mri(ptid, vc)
            mri_list.append(mri_tensor)
            mri_valid.append(filepath.is_file())

        # ---- Pad to max_visits ----
        pad_count = self.max_visits - num_visits

        # MRI: pad with zero volumes
        zero_mri = torch.zeros(1, *MRI_TARGET_SIZE, dtype=torch.float32)
        for _ in range(pad_count):
            mri_list.append(zero_mri)
            mri_valid.append(False)

        mri_tensor_all = torch.stack(mri_list, dim=0)  # (max_visits, 1, H, W, D)

        # Clinical: pad with zeros
        clinical_tensor = torch.zeros(
            self.max_visits, self.num_features, dtype=torch.float32
        )
        clinical_values = torch.tensor(
            patient["clinical"], dtype=torch.float32
        )  # (num_visits, num_features)
        clinical_tensor[:num_visits] = clinical_values

        # Diagnosis: pad with 0 (CN label — will be masked out)
        diagnosis_tensor = torch.zeros(self.max_visits, dtype=torch.long)
        diagnosis_tensor[:num_visits] = torch.tensor(
            patient["diagnosis"], dtype=torch.long
        )

        # Mask: True for real visits with valid MRI, False for padding / missing MRI
        mask = torch.zeros(self.max_visits, dtype=torch.bool)
        for i in range(num_visits):
            mask[i] = mri_valid[i]

        # Progression label
        progression = torch.tensor(patient["progression"], dtype=torch.long)

        return {
            "mri": mri_tensor_all,
            "clinical": clinical_tensor,
            "diagnosis": diagnosis_tensor,
            "progression": progression,
            "mask": mask,
            "patient_id": ptid,
            "num_visits": num_visits,
        }


# =========================================================================
# Collate function
# =========================================================================


def alzheimer_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate function for :class:`AlzheimerDataset`.

    Stacks variable-length patient sequences that have *already been padded*
    to ``max_visits`` by the dataset.  Non-tensor fields (``patient_id``,
    ``num_visits``) are collected into plain lists.

    Parameters
    ----------
    batch : list[dict]
        A list of sample dicts returned by :meth:`AlzheimerDataset.__getitem__`.

    Returns
    -------
    dict
        Batched tensors with an added leading batch dimension:

        * ``mri``          – ``(B, max_visits, 1, H, W, D)``
        * ``clinical``     – ``(B, max_visits, num_features)``
        * ``diagnosis``    – ``(B, max_visits)``
        * ``progression``  – ``(B,)``
        * ``mask``         – ``(B, max_visits)``
        * ``patient_id``   – list[str] of length B
        * ``num_visits``   – list[int] of length B
    """
    return {
        "mri": torch.stack([s["mri"] for s in batch], dim=0),
        "clinical": torch.stack([s["clinical"] for s in batch], dim=0),
        "diagnosis": torch.stack([s["diagnosis"] for s in batch], dim=0),
        "progression": torch.stack([s["progression"] for s in batch], dim=0),
        "mask": torch.stack([s["mask"] for s in batch], dim=0),
        "patient_id": [s["patient_id"] for s in batch],
        "num_visits": [s["num_visits"] for s in batch],
    }
