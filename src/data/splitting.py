# src/data/splitting.py
"""Shared groupwise train/val/test splitting utilities."""

from typing import List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd


def build_split_units(
    df: pd.DataFrame,
    split_by_individual: bool,
    individual_cols: List[str],
) -> Tuple[pd.Series, bool]:
    """Return ``(unit_series, using_individuals)`` for groupwise splitting.

    When ``split_by_individual`` is true and at least one column from
    ``individual_cols`` exists in ``df``, the unit is a composite of
    those columns — recordings sharing a unit are treated as the same
    individual/session and always land in the same split. Otherwise the
    unit is the DataFrame index (per-recording split), and a warning is
    emitted when ``split_by_individual`` was requested.
    """
    if split_by_individual:
        available = [c for c in individual_cols if c in df.columns]
        if not available:
            warnings.warn(
                f"data.split_by_individual=true but none of "
                f"{individual_cols} exist in the DataFrame. "
                f"Falling back to per-recording split. Val accuracy will "
                f"overstate cross-individual generalization.",
                stacklevel=2,
            )
        else:
            return df[available].astype(str).agg("|".join, axis=1), True
    return df.index.astype(str), False


def groupwise_split(
    df: pd.DataFrame,
    *,
    val_fraction: float,
    test_fraction: float = 0.0,
    seed: int = 42,
    split_by_individual: bool = True,
    individual_cols: Optional[List[str]] = None,
    label_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """Split ``df`` into ``(train_df, val_df, test_df, using_individuals)``.

    Splits by individual (when available and enabled) so recordings from
    the same individual never cross split boundaries.

    When ``label_column`` is provided and present with non-null values,
    units are split per class (stratified by label), routing classes
    with fewer than ``max(2, ceil(1 / val_fraction) + 1)`` unique units
    entirely to train (matching the supervised trainer's policy).
    Otherwise units are shuffled and split globally.
    """
    if val_fraction <= 0 or val_fraction >= 1.0:
        raise ValueError(f"data.val_fraction must be in (0, 1); got {val_fraction!r}")
    if test_fraction < 0 or val_fraction + test_fraction >= 1.0:
        raise ValueError(
            f"data.val_fraction + data.test_fraction must be in (0, 1); "
            f"got {val_fraction} + {test_fraction}"
        )

    work = df.reset_index(drop=True).copy()
    cols = list(individual_cols) if individual_cols is not None else []
    units_series, using_individuals = build_split_units(
        work,
        split_by_individual=split_by_individual,
        individual_cols=cols,
    )
    work["_split_unit"] = units_series

    rng = np.random.RandomState(seed)

    has_labels = (
        label_column is not None
        and label_column in work.columns
        and work[label_column].notna().any()
    )

    if not has_labels:
        unique_units = np.array(work["_split_unit"].unique())
        rng.shuffle(unique_units)
        n = len(unique_units)
        n_test = int(round(n * test_fraction)) if test_fraction > 0 else 0
        n_val = max(1, int(round(n * val_fraction))) if n >= 2 else 0
        while n_val + n_test >= n and n > 0:
            if n_test > 0:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break
        val_units = set(unique_units[:n_val])
        test_units = set(unique_units[n_val : n_val + n_test]) if n_test > 0 else set()
        train_units = set(unique_units[n_val + n_test :])
        train_df = work[work["_split_unit"].isin(train_units)].drop(
            columns=["_split_unit"]
        ).reset_index(drop=True)
        val_df = work[work["_split_unit"].isin(val_units)].drop(
            columns=["_split_unit"]
        ).reset_index(drop=True)
        test_df = work[work["_split_unit"].isin(test_units)].drop(
            columns=["_split_unit"]
        ).reset_index(drop=True)
        return train_df, val_df, test_df, using_individuals

    # Label-stratified unit-level split (matching supervised policy).
    # Rows with missing labels are split globally by unit alongside labeled eval classes.
    unlabeled_df = work[work[label_column].isna()].copy()
    labeled_df = work[work[label_column].notna()].copy()

    unit_per_class = labeled_df.groupby(label_column)["_split_unit"].nunique()
    min_units = max(2, int(np.ceil(1.0 / val_fraction)) + 1)
    eval_classes = unit_per_class[unit_per_class >= min_units].index
    rare_classes = unit_per_class[unit_per_class < min_units].index

    eval_df = labeled_df[labeled_df[label_column].isin(eval_classes)].copy()
    rare_df = labeled_df[labeled_df[label_column].isin(rare_classes)].copy()

    if len(rare_classes) > 0:
        unit_word = "individuals" if using_individuals else "recordings"
        print(
            f"⚠️  {len(rare_classes)} classes have <{min_units} "
            f"{unit_word}; routing them entirely to train "
            f"({len(rare_df)} rows)"
        )

    if len(eval_df) == 0:
        print(
            f"⚠️  All {len(rare_classes)} classes have <{min_units} "
            f"split units. Training without validation/test split."
        )
        train_df = pd.concat([rare_df, unlabeled_df], ignore_index=True)
        val_df = eval_df.iloc[:0].copy()
        test_df = eval_df.iloc[:0].copy()
    else:
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []

        for _, group in eval_df.groupby(label_column):
            units = np.array(group["_split_unit"].unique())
            rng.shuffle(units)
            n = len(units)

            n_test = int(round(n * test_fraction)) if test_fraction > 0 else 0
            n_val = max(1, int(round(n * val_fraction)))

            while n_val + n_test >= n:
                if n_test > 0:
                    n_test -= 1
                elif n_val > 1:
                    n_val -= 1
                else:
                    break

            val_units = set(units[:n_val])
            test_units = set(units[n_val : n_val + n_test]) if n_test > 0 else set()
            train_units = set(units[n_val + n_test :])

            train_idx.extend(
                group.index[group["_split_unit"].isin(train_units)].tolist()
            )
            val_idx.extend(
                group.index[group["_split_unit"].isin(val_units)].tolist()
            )
            test_idx.extend(
                group.index[group["_split_unit"].isin(test_units)].tolist()
            )

        train_parts = [eval_df.loc[train_idx], rare_df]
        val_parts = [eval_df.loc[val_idx]]
        test_parts = [eval_df.loc[test_idx]]

        # Assign any unlabeled rows by unit (without leaking units already placed).
        if len(unlabeled_df) > 0:
            assigned_train = set(pd.concat(train_parts)["_split_unit"].unique())
            assigned_val = set(pd.concat(val_parts)["_split_unit"].unique())
            assigned_test = set(pd.concat(test_parts)["_split_unit"].unique())
            unlabeled_units = []
            for u in unlabeled_df["_split_unit"].unique():
                if u in assigned_train:
                    train_parts.append(unlabeled_df[unlabeled_df["_split_unit"] == u])
                elif u in assigned_val:
                    val_parts.append(unlabeled_df[unlabeled_df["_split_unit"] == u])
                elif u in assigned_test:
                    test_parts.append(unlabeled_df[unlabeled_df["_split_unit"] == u])
                else:
                    unlabeled_units.append(u)
            if unlabeled_units:
                arr = np.array(unlabeled_units)
                rng.shuffle(arr)
                nu = len(arr)
                n_test_u = int(round(nu * test_fraction)) if test_fraction > 0 else 0
                n_val_u = max(1, int(round(nu * val_fraction))) if nu >= 2 else 0
                while n_val_u + n_test_u >= nu and nu > 0:
                    if n_test_u > 0:
                        n_test_u -= 1
                    elif n_val_u > 1:
                        n_val_u -= 1
                    else:
                        break
                vu = set(arr[:n_val_u])
                tu = set(arr[n_val_u : n_val_u + n_test_u]) if n_test_u > 0 else set()
                tru = set(arr[n_val_u + n_test_u :])
                train_parts.append(unlabeled_df[unlabeled_df["_split_unit"].isin(tru)])
                val_parts.append(unlabeled_df[unlabeled_df["_split_unit"].isin(vu)])
                test_parts.append(unlabeled_df[unlabeled_df["_split_unit"].isin(tu)])

        train_df = pd.concat(train_parts, ignore_index=True)
        val_df = pd.concat(val_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)

    train_df = train_df.drop(columns=["_split_unit"]).reset_index(drop=True)
    val_df = val_df.drop(columns=["_split_unit"]).reset_index(drop=True)
    test_df = test_df.drop(columns=["_split_unit"]).reset_index(drop=True)
    return train_df, val_df, test_df, using_individuals
