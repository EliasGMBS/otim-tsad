"""Confere se os jets.AOD.*.root de uma pasta estão inteiros e lista os números que faltam.
Uso: python diag/checa_root.py /caminho/AOD_deadcells"""
import sys, glob, os, uproot
bons, ruins = [], []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "**", "jets.AOD*.root"), recursive=True)):
    try:
        t = uproot.open(f)["CollectionTree"]
        n = t.num_entries
        t["EventInfoContainer_Events.eventNumber"].array(entry_start=n - 1, entry_stop=n)
        bons.append(os.path.basename(f))
    except Exception as e:
        ruins.append(f); print("RUIM:", f, type(e).__name__)
print(f"{len(bons)} bons, {len(ruins)} ruins (de 132 esperados)")
nums = sorted(int(b.split(".")[2]) for b in bons)
print("faltam:", sorted(set(range(132)) - set(nums)))
sys.exit(1 if ruins or len(bons) < 132 else 0)
