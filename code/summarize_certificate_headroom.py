"""Compare margin use of fine and uniform certificates from results/certificate_headroom.json."""

import json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
d = json.load(
    open(Path(__file__).resolve().parents[1] / "results" / "certificate_headroom.json", encoding="utf-8")
)


def cmp(study, fine, uni):
    rows = d[study]["rows"]
    F = {(r["dataset"], r["record"], r["seed"]): r for r in rows if r["id"] == fine}
    U = {(r["dataset"], r["record"], r["seed"]): r for r in rows if r["id"] == uni}
    less = [k for k in F if F[k]["max_consumed"] < U[k]["max_consumed"]]
    more = [k for k in F if F[k]["max_consumed"] > U[k]["max_consumed"]]
    unres_f = sum(F[k]["nonzero_width_scored"] > 0 for k in F)
    unres_u = sum(U[k]["nonzero_width_scored"] > 0 for k in U)
    inc_f = sum(F[k]["uncertified_scored"] > 0 for k in F)
    inc_u = sum(U[k]["uncertified_scored"] > 0 for k in U)
    # Alternative definition: unresolved internal spikes in any neuron.
    ui_f = sum(F[k]["internal_unresolved"] > 0 for k in F)
    ui_u = sum(U[k]["internal_unresolved"] > 0 for k in U)
    print(
        f"{study:32s} {fine:22s} vs {uni:32s} pairs={len(F)} nonpoint(f/u)={unres_f}/{unres_u} internalUnres(f/u)={ui_f}/{ui_u} incomplete(f/u)={inc_f}/{inc_u} fineLess={len(less)} fineMore={len(more)}"
    )
    for k in less:
        print(
            "    less:",
            k,
            F[k]["max_consumed"],
            U[k]["max_consumed"],
            "uncert",
            F[k]["uncertified_scored"],
            U[k]["uncertified_scored"],
        )
    for k in more:
        print("    MORE:", k, F[k]["max_consumed"], U[k]["max_consumed"])
    # complete pairs with nonzero width
    for k in F:
        if F[k]["nonzero_width_scored"] > 0 and F[k]["uncertified_scored"] == 0:
            print(
                "    fine complete but nonpoint:",
                k,
                F[k]["max_consumed"],
                F[k]["nonzero_width_scored"],
                "first frame",
                F[k]["first_nonzero_width_frame"],
            )
    for k in U:
        if U[k]["nonzero_width_scored"] > 0 and U[k]["uncertified_scored"] == 0:
            print(
                "    uniform complete but nonpoint:",
                k,
                U[k]["max_consumed"],
                U[k]["nonzero_width_scored"],
                "first frame",
                U[k]["first_nonzero_width_frame"],
            )


cmp("recent_methods_v1", "b48_inflated", "b48_inflated_uniform_g64")
cmp("bound_storage_confirmation_v1", "b48_inflated", "b48_inflated_uniform_g64")
cmp("recent_external_v1", "b48_inflated", "b48_inflated_uniform_g64")
cmp("recent_methods_v1", "logquad_b48_inflated", "logquad_b48_inflated_uniform_g64")
cmp("recent_external_v1", "logquad_b48_inflated", "logquad_b48_inflated_uniform_g64")
cmp("bound_storage_inflated_v1", "b32_inflated", "b32_inflated_uniform_g64")
cmp("bound_storage_confirmation_v1", "b48_inflated", "b48_samebank_full64")
# Consistency checks.
for s, v in d.items():
    print(
        s,
        "rows_without_npz",
        v["rows_without_npz"],
        "arms ok:",
        all(
            a["recert_mismatch"] == 0
            and a["row_mismatch"] == 0
            and a["max_point_mismatch"] < 1e-9
            and a["all_points_inside"]
            for a in v["arms"]
        ),
    )
# Reserved pairs: paired gains.
rows = d["bound_storage_confirmation_v1"]["rows"]
F = {(r["dataset"], r["record"], r["seed"]): r for r in rows if r["id"] == "b48_inflated"}
U = {(r["dataset"], r["record"], r["seed"]): r for r in rows if r["id"] == "b48_inflated_uniform_g64"}
g = {
    k: U[k]["uncertified_scored"] - F[k]["uncertified_scored"]
    for k in F
    if U[k]["uncertified_scored"] != F[k]["uncertified_scored"]
}
print("519 gains", g, "sum", sum(g.values()))
