"""
Two fully transparent reference generators. They are scored with exactly the same code as CTGAN, so the
CTGAN numbers can be read against a known floor and a known ceiling instead of in isolation.
"""
import pandas as pd

INDEPENDENT = "Reference: independent marginals"
COPIES = "Reference: member copies"

DESCRIPTIONS = {
    INDEPENDENT: "Each column is resampled on its own from the training records. Single-column shapes are kept, "
                 "relationships between columns are destroyed. Expected: good fidelity per column, poor pair trends and predictive utility.",
    COPIES: "Random copies of the training records. Expected: near-perfect utility and the highest privacy risk. "
            "This is the worst case that any real generator should stay well below.",
}


def independent_marginals(members, n_rows, seed):
    columns = {}
    for i, col in enumerate(members.columns):
        columns[col] = members[col].sample(n=n_rows, replace=True, random_state=seed + i).to_numpy()
    return pd.DataFrame(columns, columns=list(members.columns))


def member_copies(members, n_rows, seed):
    return members.sample(n=n_rows, replace=True, random_state=seed).reset_index(drop=True)


def build_references(members, n_rows, seed):
    return {INDEPENDENT: independent_marginals(members, n_rows, seed), COPIES: member_copies(members, n_rows, seed)}
