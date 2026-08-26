"""
Rule-level introspection shared by the ILP classifiers.

An induced theory is a list of clauses, and the two questions asked of it in the
write-up are duals of the same table: which rules cover a given example, and how
many examples a given rule covers. `RuleCoverageMixin` derives both from a single
primitive, `rule_hits`, so the two answers cannot disagree; a classifier only has
to say how it asks its own engine which clauses fired.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


class RuleCoverageMixin:
    """
    `explain` and `rule_coverage` on top of a per-classifier `rule_hits`.

    Requires the classifier to provide `get_theory()` (the clauses, in the same
    order as the columns of `rule_hits`) and, for the label-aware columns of
    `rule_coverage`, the `_label_lookup_` set by `fit`.
    """

    # Set by the classifier's `fit`: the caller's own labels indexed by the 0/1
    # outcome, so `_label_lookup_[1]` is the class the theory was induced for.
    _label_lookup_: np.ndarray

    def get_theory(self) -> list[str]:  # pragma: no cover - provided by the classifier
        raise NotImplementedError

    def rule_hits(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Which rules fire on which examples.

        Args:
            X: Examples, in the same (transformed) form `fit` was given. For a
                pipeline that means `pipe[:-1].transform(X)`, not the raw frame.

        Returns:
            A boolean frame indexed like `X`, one column per rule, numbered from 1
            so that column `n` is `get_theory()[n - 1]`. An empty theory gives a
            frame with no columns.
        """
        raise NotImplementedError

    def explain(self, X: pd.DataFrame) -> pd.Series:
        """
        The rules covering each example.

        Args:
            X: Examples, in the same (transformed) form `fit` was given.

        Returns:
            A series indexed like `X`, each element the list of clauses that cover
            that example -- empty for an example the theory does not cover.
        """
        hits = self.rule_hits(X)
        theory = self.get_theory()
        return pd.Series(
            [
                [clause for clause, fired in zip(theory, row) if fired]
                for row in hits.to_numpy()
            ],
            index=hits.index,
            name="rules",
            dtype=object,
        )

    def rule_coverage(
        self, X: pd.DataFrame, y: Sequence[Any] | None = None
    ) -> pd.DataFrame:
        """
        How many examples each rule covers.

        Args:
            X: Examples, in the same (transformed) form `fit` was given.
            y: Optional true labels for `X`. Given them, the per-rule quality
                columns (`pos_covered`, `neg_covered`, `precision`, `recall`,
                `accuracy`) are reported as well.

        Returns:
            One row per rule, ordered as `get_theory()`, with `rule` (1-based),
            `covered`, `unique_covered` (examples no other rule covers) and
            `clause`. Theory-level totals are in `.attrs`.
        """
        hits = self.rule_hits(X)
        theory = self.get_theory()
        n_examples = len(hits)
        # A rule's own contribution: the examples the rest of the theory misses.
        sole_rule = hits.sum(axis=1) == 1

        is_pos = None
        n_pos = None
        if y is not None:
            is_pos = pd.Series(
                np.asarray(y) == self._label_lookup_[1], index=hits.index
            )
            n_pos = int(is_pos.sum())

        rows = []
        for number, clause in enumerate(theory, start=1):
            fires = hits[number]
            covered = int(fires.sum())
            row: dict[str, Any] = {
                "rule": number,
                "covered": covered,
                "unique_covered": int((fires & sole_rule).sum()),
            }
            if is_pos is not None and n_pos is not None:
                pos_covered = int((fires & is_pos).sum())
                neg_covered = covered - pos_covered
                n_neg = n_examples - n_pos
                row |= {
                    "pos_covered": pos_covered,
                    "neg_covered": neg_covered,
                    # As if this rule alone were the theory: its positives, plus
                    # every negative it correctly leaves uncovered.
                    "accuracy": (pos_covered + (n_neg - neg_covered)) / n_examples
                    if n_examples
                    else float("nan"),
                    "precision": pos_covered / covered if covered else float("nan"),
                    "recall": pos_covered / n_pos if n_pos else float("nan"),
                }
            row["clause"] = clause
            rows.append(row)

        summary = pd.DataFrame(rows)
        theory_fires = (
            hits.any(axis=1)
            if len(hits.columns)
            else pd.Series(False, index=hits.index, dtype=bool)
        )
        summary.attrs["n_examples"] = n_examples
        summary.attrs["theory_covered"] = int(theory_fires.sum())
        if is_pos is not None:
            summary.attrs["n_pos"] = n_pos
            summary.attrs["theory_pos_covered"] = int((theory_fires & is_pos).sum())
        return summary
