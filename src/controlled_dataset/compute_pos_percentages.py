"""
Add the active_per_pos_percent / active_all_pos_percent columns to the CSVs
produced by extract_controlled_latents.py.

- active_per_pos_percent: share of the latents in L*_{upos} (the token's own
  PoS group) that fire on the token.
- active_all_pos_percent: JSON dict {pos: share of L*_pos active on the token}
  for every PoS group.
"""
import os
import argparse
import pickle
import json
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Add POS activation percentage columns to token DataFrames."
    )
    parser.add_argument(
        "--input_dir", required=True,
        help="Directory containing CSVs from extract_controlled_latents.py.",
    )
    parser.add_argument(
        "--pickle_path", required=True,
        help="Path to important_act_per_pos pickle.",
    )
    parser.add_argument(
        "--output_dir", default=None,
        help="Output directory (defaults to input_dir, overwrites in place).",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or args.input_dir
    os.makedirs(output_dir, exist_ok=True)

    with open(args.pickle_path, "rb") as fh:
        important_act_per_pos = pickle.load(fh)
    all_pos_tags = sorted(important_act_per_pos.keys())

    csv_files = sorted(f for f in os.listdir(args.input_dir) if f.endswith(".csv"))
    if not csv_files:
        print("No CSV files found in input_dir.")
        return

    for csv_file in csv_files:
        csv_path = os.path.join(args.input_dir, csv_file)
        print(f"Processing {csv_file}...")
        df = pd.read_csv(csv_path)
        col_set = set(df.columns)

        # active_per_pos_percent: vectorised per-POS computation
        df["active_per_pos_percent"] = float("nan")
        for pos in all_pos_tags:
            mask = df["upos"] == pos
            if not mask.any():
                continue
            feat_list = [f for f in important_act_per_pos[pos] if f in col_set]
            n_total = len(important_act_per_pos[pos])
            if feat_list and n_total > 0:
                df.loc[mask, "active_per_pos_percent"] = (
                    (df.loc[mask, feat_list] > 0).sum(axis=1) / n_total
                )
            else:
                df.loc[mask, "active_per_pos_percent"] = 0.0

        # active_all_pos_percent: vectorised, then serialised to JSON per row
        tmp_cols = {}
        for pos in all_pos_tags:
            feat_list = [f for f in important_act_per_pos[pos] if f in col_set]
            n_total = len(important_act_per_pos[pos])
            col_name = f"_tmp_{pos}"
            tmp_cols[pos] = col_name
            if feat_list and n_total > 0:
                df[col_name] = (df[feat_list] > 0).sum(axis=1) / n_total
            else:
                df[col_name] = 0.0

        df["active_all_pos_percent"] = df.apply(
            lambda row: json.dumps({pos: round(row[tmp_cols[pos]], 6) for pos in all_pos_tags}),
            axis=1,
        )
        df.drop(columns=list(tmp_cols.values()), inplace=True)

        out_path = os.path.join(output_dir, csv_file)
        df.to_csv(out_path, index=False)
        print(f"  Saved: {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
