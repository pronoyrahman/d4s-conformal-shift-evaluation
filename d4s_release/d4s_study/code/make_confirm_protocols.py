"""Generate the concrete confirmatory run protocols from the registered template and the development choice.
Usage: python -I make_confirm_protocols.py <d4s_study_dir>"""
import hashlib
import json
import os
import sys

D = sys.argv[1]
tp = os.path.join(D, "protocols", "confirm_protocol_template.json")
T = json.load(open(tp))
dev = json.load(open(os.path.join(D, "protocols", "dev_protocol.json")))
sel = json.load(open(os.path.join(D, "results", "dev_selection.json")))
ch = next(v for v in dev["d4s_variants"] if v["name"] == sel["chosen"])
base = {"kappa_frac": ch["kappa_frac"], "gate": ch["gate"], "union": ch["union"], "rounds": 1}
V = [dict(base, name="D4S"),
     dict(base, name="abl_no_gate", gate=False),
     dict(base, name="abl_no_union", union=False),
     dict(base, name="abl_no_shrink", kappa_frac=0.0),
     dict(base, name="abl_no_cbbn", rounds=0),
     dict(base, name="abl_loop3", rounds=3),
     {"name": "A_D4_original", "kappa_frac": 0.0, "rounds": 3, "gate": False, "union": False}]
# Amendment (logged before any confirmatory run): when the chosen configuration already has gate/union switched
# off, the template's "no_gate"/"no_union" ablations duplicate D4S. Two EXPLORATORY, non-gating variants are added
# so the safeguards are still evaluated: chosen + gate, chosen + union.
if not base["gate"]:
    V.append(dict(base, name="explore_plus_gate", gate=True))
if not base["union"]:
    V.append(dict(base, name="explore_plus_union", union=True))
common = {"alpha": T["alpha"], "d4s_variants": V, "null_bootstrap": dev["null_bootstrap"], "null_level": dev["null_level"],
          "source_prior": dev["source_prior"], "run_eacp": True,
          "template_md5": hashlib.md5(open(tp, "rb").read()).hexdigest(), "dev_choice": sel["chosen"]}
s = T["synthetic"]
synth = dict(common, experiment_id="d4s_confirm_synth", study="confirm_synth", models=s["models"], sizes=s["sizes"],
             prevalence=s["prevalence"], corruptions=s["corruptions"], severity_index=s["severity_index"],
             conditions=s["conditions"], draws_per_model=s["draws_per_model"], seed=s["seed"])
n = T["natural"]
# Amendment (compute; logged before any confirmatory run): the two 3-round variants (abl_loop3, A_D4_original)
# cost 6 extra forward passes over ~1600 target images per natural draw; they are dropped from the natural study
# only (they remain in the synthetic study). Gates involve only D4S and the baselines.
common_nat = dict(common, d4s_variants=[v for v in V if v["name"] not in ("abl_loop3", "A_D4_original")])
nat = dict(common_nat, experiment_id="d4s_confirm_natural", study="natural", models=n["models"], sizes=n["sizes"],
           site_table=n["site_table"], site_table_md5=n["site_table_md5"], target_fracs=n["target_fracs"],
           control_cal_frac=n["control_cal_frac"], conditions=n["conditions"], draws_per_model=n["draws_per_model"], seed=n["seed"])
json.dump(synth, open(os.path.join(D, "protocols", "confirm_synth.json"), "w"), indent=1)
json.dump(nat, open(os.path.join(D, "protocols", "confirm_natural.json"), "w"), indent=1)
json.dump(base, open(os.path.join(D, "code", "d4s_chosen_config.json"), "w"), indent=1)
print("chosen:", sel["chosen"], base)
