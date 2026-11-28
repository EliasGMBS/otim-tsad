import pandas as pd
df = pd.read_csv("data/deadcells/events_labeled.csv")
te = df[df.split == "test"].copy()
te["sem_cluster"] = te.n_clusters == 0

for nome, sub in [("EM DEFEITO", te[te.state]), ("NORMAL LIMPO", te[te.clean])]:
    print(f"\n{nome}: {len(sub)} eventos")
    print(pd.crosstab(sub.label_event, sub.sem_cluster, margins=True,
                      rownames=["perturbado"], colnames=["sem cluster"]))

d = te[te.state]
p_sc_pert = d[d.label_event].sem_cluster.mean()
p_sc_nao = d[~d.label_event].sem_cluster.mean()
p_pert_sc = d[d.sem_cluster].label_event.mean()
print(f"\nP(sem cluster | perturbado)     = {p_sc_pert:.3f}")
print(f"P(sem cluster | não perturbado) = {p_sc_nao:.3f}   (normal limpo: {te[te.clean].sem_cluster.mean():.3f})")
print(f"P(perturbado | sem cluster)     = {p_pert_sc:.3f}")
print("\nentre eventos COM cluster, no período de defeito:")
print(d[~d.sem_cluster].groupby("label_event")[["n_clusters", "e_mean", "weta2_mean"]].median())
