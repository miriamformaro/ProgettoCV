"""
Modulo per lo split Train/Validation raggruppato per video (vidx)
e per la generazione di val_gt.json nello stesso formato di test_gt.json.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def _to_python(obj):
    """Converte ricorsivamente array numpy e scalari in tipi nativi Python per JSON."""
    if isinstance(obj, np.ndarray):
        return [_to_python(x) for x in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if not np.isnan(obj) else float("nan")
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (list, tuple)):
        return [_to_python(x) for x in obj]
    return obj


def dataframe_to_gt_json(df: pd.DataFrame) -> dict:
    """
    Converte un DataFrame (stile train.pkl / val_split.pkl) nel dizionario JSON
    compatibile al 100% con evaluation.ipynb e test_gt.json.
    """
    gt_dict = {}
    for img_name, group in df.groupby("image_name", sort=False):
        gt_dict[str(img_name)] = {}
        for idx, (_, row) in enumerate(group.iterrows()):
            gt_dict[str(img_name)][str(idx)] = {
                "bbox": _to_python(row["bbox"]),
                "keypoints": _to_python(row["keypoints"]),
                "visibility": [int(v) for v in np.asarray(row["visibility"]).tolist()],
                "scale": float(row["scale"]) if pd.notna(row["scale"]) else 1.0,
                "objpos": _to_python(row["objpos"]),
                "head_bbox": _to_python(row["head_bbox"]),
            }
    return gt_dict


def create_train_val_split(
    train_pkl_path: str,
    output_dir: str,
    val_size: float = 0.15,
    seed: int = 42,
):
    """
    Divide train.pkl in train_split.pkl e val_split.pkl garantendo che tutte le
    immagini dello stesso video (vidx) finiscano nello stesso split (zero data leakage).
    Se vidx manca, usa image_name come fallback.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_pickle(train_pkl_path).reset_index(drop=True)

    # Raggruppamento per video ID con fallback su image_name se vidx è NaN
    groups = df["vidx"].where(df["vidx"].notna(), df["image_name"]).astype(str)

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    # Verifica assenza di data leakage
    train_groups = set(groups.iloc[train_idx])
    val_groups = set(groups.iloc[val_idx])
    assert len(train_groups & val_groups) == 0, "ERRORE: Data leakage rilevato su vidx!"
    assert len(set(train_df["image_name"]) & set(val_df["image_name"])) == 0, "ERRORE: Immagini condivise!"

    train_out = os.path.join(output_dir, "train_split.pkl")
    val_out = os.path.join(output_dir, "val_split.pkl")
    val_gt_out = os.path.join(output_dir, "val_gt.json")

    train_df.to_pickle(train_out)
    val_df.to_pickle(val_out)

    val_gt = dataframe_to_gt_json(val_df)
    with open(val_gt_out, "w", encoding="utf-8") as f:
        json.dump(val_gt, f)

    print(f"Split completato senza data leakage (seed={seed}):")
    print(f"  Train: {len(train_df)} persone | {train_df['image_name'].nunique()} immagini | {len(train_groups)} video")
    print(f"  Val  : {len(val_df)} persone | {val_df['image_name'].nunique()} immagini | {len(val_groups)} video")
    print(f"  File salvati in: {output_dir}")
    return train_df, val_df, val_gt


def create_subset_by_video(df: pd.DataFrame, frac: float = 0.25, seed: int = 42) -> pd.DataFrame:
    """Estrae una porzione del training set mantenendo i video (vidx) interi, per test rapidi."""
    groups = df["vidx"].where(df["vidx"].notna(), df["image_name"]).astype(str)
    splitter = GroupShuffleSplit(n_splits=1, train_size=frac, random_state=seed)
    sub_idx, _ = next(splitter.split(df, groups=groups))
    return df.iloc[sub_idx].reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Crea split Train/Val per vidx")
    parser.add_argument("--train_pkl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./splits")
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    create_train_val_split(args.train_pkl, args.output_dir, args.val_size, args.seed)
