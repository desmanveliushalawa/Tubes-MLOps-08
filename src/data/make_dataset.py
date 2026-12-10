from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.data.validation import validate_raw_data


def main() -> None:
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)["data"]

    df = pd.read_csv(params["raw_path"])
    df = validate_raw_data(df)

    # Buang kolom leakage agar model tidak "curang"
    df = df.drop(columns=params["leakage_columns"], errors="ignore")
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0)
    df["company"] = df["company"].fillna(0)
    df = df.dropna(subset=["adr"]).reset_index(drop=True)

    # Split berbasis waktu: v1 (2015-2016) vs batch baru (2017)
    df_v1 = df[df["arrival_date_year"].isin(params["v1_years"])].copy()
    df_batch_new = df[df["arrival_date_year"].isin(params["batch_new_years"])].copy()

    train_val, test = train_test_split(
        df_v1,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df_v1["is_canceled"],
    )
    val_ratio = params["val_size"] / (1.0 - params["test_size"])
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        random_state=params["random_state"],
        stratify=train_val["is_canceled"],
    )

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out_dir / "train.parquet", index=False)
    val.to_parquet(out_dir / "val.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)
    df_batch_new.to_parquet(out_dir / "batch_new.parquet", index=False)

    print(
        f"Berhasil! train={len(train)}, val={len(val)}, "
        f"test={len(test)}, batch_new={len(df_batch_new)}"
    )


if __name__ == "__main__":
    main()