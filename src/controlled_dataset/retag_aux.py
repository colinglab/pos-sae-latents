"""
Retag auxiliary/copular `be` and `have` as AUX in the controlled-dataset CSVs (Fig. 7).

Stanza tags *is / was / have / had* in the controlled templates as VERB. For the
PoS-additivity figure (Fig. 7) these are retagged as AUX with a deliberately
blunt lemma rule: any token with upos == VERB and lemma in AUX_LEMMAS becomes
AUX. Note that this also retags lexical possessive *have* in "I have a dog";
pass --aux_lemmas be to keep it VERB.

Only `upos` and the upos-dependent `active_per_pos_percent` column change; no
activation value is touched. The released CSVs in
data/controlled_dataset/latents_layer30/ are the original (un-retagged) Stanza
output; Fig. 7 is drawn from the output of this script.

Usage:
    python retag_aux.py \
        --input_dir  data/controlled_dataset/latents_layer30 \
        --output_dir data/controlled_dataset/latents_layer30_aux \
        --pickle_path data/controlled_dataset/important_act_per_pos_layer30.pkl
"""
import os
import argparse
import pickle

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Retag VERB be/have as AUX in controlled-dataset CSVs.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--pickle_path", required=True, help="important_act_per_pos_layer{N}.pkl")
    parser.add_argument("--aux_lemmas", nargs="+", default=["be", "have"])
    args = parser.parse_args()

    if os.path.abspath(args.input_dir) == os.path.abspath(args.output_dir):
        parser.error("--output_dir must differ from --input_dir (the originals are kept untouched).")
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.pickle_path, "rb") as fh:
        groups = {p: sorted(set(v)) for p, v in pickle.load(fh).items()}
    aux_lemmas = set(args.aux_lemmas)

    total = 0
    for name in sorted(f for f in os.listdir(args.input_dir) if f.endswith(".csv")):
        df = pd.read_csv(os.path.join(args.input_dir, name))
        m = (df["upos"] == "VERB") & (df["lemma"].isin(aux_lemmas))
        total += int(m.sum())
        df.loc[m, "upos"] = "AUX"

        if "active_per_pos_percent" in df.columns:  # depends on upos, so recompute
            have = set(df.columns)
            df["active_per_pos_percent"] = np.nan
            for pos, latents in groups.items():
                sel = df["upos"] == pos
                if not sel.any():
                    continue
                feats = [l for l in latents if l in have]
                df.loc[sel, "active_per_pos_percent"] = (
                    (df.loc[sel, feats] > 0).sum(axis=1) / len(latents) if feats else 0.0
                )

        df.to_csv(os.path.join(args.output_dir, name), index=False)
        print(f"  {name}: {int(m.sum())} rows retagged")

    print(f"Done: {total} VERB rows retagged as AUX -> {args.output_dir}")


if __name__ == "__main__":
    main()
