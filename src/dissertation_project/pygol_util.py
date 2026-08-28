# mypy: ignore-errors
"""
Run PyGol's Prolog-backed calls in a fresh OS process.

PyGol consults background knowledge into the single global SWI-Prolog engine shared by the
whole Python session, which pollutes the space with BK and queries. Each call to Prolog
gets it's own process, which starts a new Prolog instance, and avoids data leakage.

Also, PyGol is made to run in temporary working directories, as it uses scratch files
`copy_bk.pl` and `test_bk.pl`. This avoids conflicts when reading/writing from temp files.

NOTE: It's necessary to use `if __name__ == "__main__":` because each process uses `spawn`
start method to begin with fully fresh context. This might also make it incompatible with
sklearn's loky prallelism backend.
"""

import multiprocessing
import os
import random
import re
import shutil
import string
import tempfile
from collections.abc import Generator, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
from PyGol import (
    prepare_examples,
    prepare_logic_rules,
    read_constants_meta_info,
)
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from dissertation_project.rules import RuleCoverageMixin

# Use `spawn` to create a completely fresh uncontaminated Prolog session.
_mp_context = multiprocessing.get_context("spawn")

# `prepare_logic_rules` names rows positionally, so example `e_<i>` is row `i`.
EXAMPLE_ID = re.compile(r"\(e_(\d+)\)")

# Pin PYTHONHASHSEED, since PyGol randomises rule search based on it.
# Each isolated child process in which PyGol is run sets this hash seed.
# Set to None to let children randomise
CHILD_HASH_SEED: str | None = "0"


@contextmanager
def _pinned_child_hash_seed() -> Generator[None]:
    """
    Pin PYTHONHASHSEED for any process spawned inside this block. Sets environment
    variable at the beginning of a child process.
    """
    if CHILD_HASH_SEED is None:
        yield
        return
    previous = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = CHILD_HASH_SEED
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = previous


def _set_prolog_cwd(path: str) -> None:
    """
    Point SWI-Prolog's working directory at `path`.

    SWIPL keeps it's own working directory, so this keeps it synchronized with the
    directory that is manually set for PyGol.
    """
    import janus_swi as janus

    janus.query_once("working_directory(_, Dir)", {"Dir": path})


@contextmanager
def _private_workdir() -> Generator[None]:
    """
    Run in a throwaway working directory.

    PyGol writes two fixed scratch filenames into the current working directory
    (`copy_bk.pl` and `test_bk.pl`). This avoids child processes concurrently
    writing and reading from the same temporary files.

    This happens inside the child proces, so it doesn't affect parent or siblings
    """
    original = os.getcwd()
    workdir = tempfile.mkdtemp(prefix="pygol_")
    os.chdir(workdir)
    _set_prolog_cwd(workdir)
    try:
        yield
    finally:
        os.chdir(original)
        _set_prolog_cwd(original)
        shutil.rmtree(workdir, ignore_errors=True)


def _analysis_worker(
    theory: list[str], bk_file: str, goals: list[str]
) -> dict[str, Any]:
    """
    Run `analysis_theory_examples` in this (fresh) interpreter.

    PyGol is imported here rather than at module scope so that SWI-Prolog initialises
    inside the child. Exceptions are returned rather than raised because janus'
    `PrologError` does not reliably survive pickling back to the parent.
    """
    from PyGol import analysis_theory_examples

    try:
        with _private_workdir():
            result = analysis_theory_examples(theory, bk_file, goals, verbose=False)
    except Exception as e:  # noqa: BLE001 (catchall for janus)
        return {"status": "error", "error": f"{type(e).__name__}: {e}"}
    return {"status": "ok", "result": dict(result)}


def isolated_analysis_theory_examples(
    theory: Sequence[str],
    bk_file: str | Path,
    goals: Iterable[str],
    timeout: float | None = None,
) -> dict[str, list[str]]:
    """
    Which goals the theory covers, from a PyGol process that starts clean.

    Args:
        theory: Induced rules, as returned by `pygol_learn(...).hypothesis`.
        bk_file: Background knowledge to consult, e.g. one written by `prepare_logic_rules`.
        goals: Prolog goals to test, e.g. `["target(e_0).", "target(e_1)."]`.
        timeout: Seconds to wait for the child. `None` waits indefinitely.

    Returns:
        `{goal: [rules that covered it]}`, containing only the goals that were covered.

    Raises:
        RuntimeError: The child raised, or died without returning a result.
        TimeoutError: The child did not finish within `timeout`.
    """
    theory, goals = list(theory), list(goals)
    # Absolute paths because worker runs in private dir
    bk_file = str(Path(bk_file).resolve())

    try:
        with (
            _pinned_child_hash_seed(),
            ProcessPoolExecutor(max_workers=1, mp_context=_mp_context) as pool,
        ):
            response = pool.submit(_analysis_worker, theory, bk_file, goals).result(
                timeout=timeout
            )
    except BrokenProcessPool as e:
        raise RuntimeError(
            f"PyGol worker died while consulting {bk_file!r}: {e}"
        ) from e
    except TimeoutError:
        raise TimeoutError(
            f"PyGol worker exceeded {timeout}s while consulting {bk_file!r}."
        ) from None

    if response["status"] != "ok":
        raise RuntimeError(
            f"PyGol failed while consulting {bk_file!r}: {response['error']}"
        )
    return response["result"]


def _learn_worker(
    bk_file: str,
    constants: Any,
    positive_examples_file: str,
    negative_examples_file: str,
    positive_bottom_clause_file: str,
    negative_bottom_clause_file: str,
    tqdm_disable: bool,
    learn_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """
    Saturate and learn in this (fresh) interpreter.

    These are the only two steps of `fit` that touch Prolog, so running them here keeps
    the parent's engine clean. It also contains PyGol's fixing of the global random state,
    which avoid issues with program names in the `PyGolClassifier`.
    """
    import io
    from contextlib import redirect_stdout

    from PyGol import bottom_clause_generation, pygol_learn, pygol_train_test_split

    # Capture PyGol's verbosity and redirect to stdout
    captured = io.StringIO()
    try:
        with _private_workdir(), redirect_stdout(captured):
            bottom_clause_generation(
                file=bk_file,
                constant_set=constants,
                container="dict",
                positive_example=positive_examples_file,
                negative_example=negative_examples_file,
                positive_file_dictionary=positive_bottom_clause_file,
                negative_file_dictionary=negative_bottom_clause_file,
                tqdm_disable=tqdm_disable,
            )
            # test_size=0 just to get the examples in the format pygol_learn wants
            train_p, _, train_n, __ = pygol_train_test_split(
                test_size=0,
                shuffle=False,
                positive_file_dictionary=positive_bottom_clause_file,
                negative_file_dictionary=negative_bottom_clause_file,
            )
            model = pygol_learn(
                Training_pos=train_p, Training_neg=train_n, file=bk_file, **learn_kwargs
            )
    except Exception as e:  # noqa: BLE001 (intentional catchall)
        return {
            "status": "error",
            "error": f"{type(e).__name__}: {e}",
            "stdout": captured.getvalue(),
        }

    return {
        "status": "ok",
        "train_p": train_p,
        "train_n": train_n,
        "hypothesis": model.hypothesis if model is not None else None,
        "stdout": captured.getvalue(),
    }


def isolated_pygol_learn(
    bk_file: str | Path,
    constants: Any,
    positive_examples_file: str | Path,
    negative_examples_file: str | Path,
    positive_bottom_clause_file: str | Path,
    negative_bottom_clause_file: str | Path,
    tqdm_disable: bool,
    learn_kwargs: dict[str, Any],
    timeout: float | None = None,
) -> dict[str, Any]:
    """
    Saturate BC and learn in a PyGol process that starts clean.

    Covers `bottom_clause_generation` -> `pygol_train_test_split` -> `pygol_learn` in one
    child, since they are the Prolog-touching part of a fit.

    Args:
        learn_kwargs: Search settings forwarded to `pygol_learn`.

    Returns:
        Dictionary containing `{"train_p", "train_n", "hypothesis"}`.

    Raises:
        RuntimeError: PyGol raised in the child, or the child died.
        TimeoutError: The child did not finish within `timeout`.
    """
    # Absolute paths because worker runs in private dir
    args = (
        str(Path(bk_file).resolve()),
        constants,
        str(Path(positive_examples_file).resolve()),
        str(Path(negative_examples_file).resolve()),
        str(Path(positive_bottom_clause_file).resolve()),
        str(Path(negative_bottom_clause_file).resolve()),
        tqdm_disable,
        dict(learn_kwargs),
    )

    try:
        with (
            _pinned_child_hash_seed(),
            ProcessPoolExecutor(max_workers=1, mp_context=_mp_context) as pool,
        ):
            response = pool.submit(_learn_worker, *args).result(timeout=timeout)
    except BrokenProcessPool as e:
        raise RuntimeError(
            f"PyGol worker died while learning from {bk_file!r}: {e}"
        ) from e
    except TimeoutError:
        raise TimeoutError(
            f"PyGol worker exceeded {timeout}s while learning from {bk_file!r}."
        ) from None

    if learn_kwargs.get("verbose") and response.get("stdout"):
        print(response["stdout"], end="")

    if response["status"] != "ok":
        raise RuntimeError(
            f"PyGol failed while learning from {bk_file!r}: {response['error']}"
        )
    return response


class PyGolClassifier(RuleCoverageMixin, ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        pos_label: str | None = None,
        io_path: str | Path = Path("pygol/"),
        clearup: bool = True,
        learn_timeout: float | None = None,
        default_div: int | None = 3,
        conditions: dict[str, int] | None = None,
        user_input: Any = None,
        tqdm_disable: bool = False,
        constant_set: list[Any] | None = None,
        meta_rule: list[Any] | None = None,
        min_pos: int = 1,
        max_neg: int = 0,
        max_literals: int = 2,
        exact_literals: bool = False,
        key_size: Any | None = None,
        distinct: bool = False,
        optimize: bool = False,
        verbose: bool = False,
        eval_fn: str = "accuracy",
        reduce_bc: bool = False,
        bc_count: int = 20,
        set_chain: bool = False,
        pi: bool = False,
        recursive: bool = False,
        rule_noise_check: bool = False,
    ) -> None:
        """
        Args:
            pos_label: The class to induce rules for. `predict` returns this label for
                rows the theory covers, and the other label for rows it does not.
                Defaults to the last class in sorted order. Note that `min_pos` and
                `max_neg` are then counts against this choice.
            default_div: Default number of bins in which numerical features are binned.
                If `None`, binning is skipped entirely by PyGol. This argument is functionally
                ignored if numerical features have been pre-binned.
            conditions: Dictionary mapping the name of a feature to the number of bins PyGol should
            split it into. Defaults to `{}`.
            user_input: Argument for `read_constants_meta_info` with unknown purpose. Defaults to `[]`.
        """
        self.pos_label = pos_label
        self.io_path = io_path
        self.clearup = clearup
        self.learn_timeout = learn_timeout

        self.default_div = default_div
        self.conditions = conditions
        self.user_input = user_input

        self.tqdm_disable = tqdm_disable

        self.constant_set = constant_set
        self.meta_rule = meta_rule
        self.min_pos = min_pos
        self.max_neg = max_neg
        self.max_literals = max_literals
        self.exact_literals = exact_literals
        self.key_size = key_size
        self.distinct = distinct
        self.optimize = optimize
        self.verbose = verbose
        self.eval_fn = eval_fn
        self.reduce_bc = reduce_bc
        self.bc_count = bc_count
        self.set_chain = set_chain
        self.pi = pi
        self.recursive = recursive
        self.rule_noise_check = rule_noise_check

    @staticmethod
    def _pygol_example_files(
        metadata_file: str | Path, target_name: str
    ) -> dict[str, str]:
        """
        Map each class label to the example file `prepare_examples` wrote it to by parsing
        the metadata file created by PyGol.

        `prepare_examples` has no notion of a positive class. It sorts the unique target
        labels and sets the first one as positive, routing it to the path that was given
        as `positive_example` (and routes the second label to `negative_example`).
        Intervention is required to tell PyGol which class should be positive.

        This function records the routing it used at the end of the meta-information file:
        a bare line holding the target column name, followed by tab-indented lines pairing
        each label with the file it went to. Parsing that back is safer than re-deriving
        the sort ourselves, since it is the routing PyGol actually used. The meta file is
        appended to rather than overwritten, so the last block wins.

        Args:
            metadata_file: Path to the PyGol-generated metadata file.
            target_name: Name of the target being predicted. This is usually the heading of
            the pandas series passed as the target.

        Returns:
            Dictionary mapping each outcome label to the name of the file containing the
            examples for of that outcome.
        """
        lines = Path(metadata_file).read_text().splitlines()
        if target_name not in lines:
            raise RuntimeError(
                f"No {target_name!r} block in {metadata_file}; cannot tell which example "
                "file PyGol wrote each class to."
            )
        # Find the beginning of the target block in the metadata file.
        # Flipping the list of lines ensures that the last target block is found.
        # This is to guard against repeated `prepare_examples` calls, which append the
        # target block to metadata. Only the last target block is considered.
        start = len(lines) - 1 - lines[::-1].index(target_name)

        mapping: dict[str, str] = {}
        for line in lines[start + 1 :]:
            if not line.startswith("\t"):
                break
            label, _, file_name = line.strip().partition("\t")
            mapping[label] = file_name
        return mapping

    @staticmethod
    def _make_io_folder(io_path: str | Path):
        # Make artifact folder and gitignore it
        Path(io_path).mkdir(exist_ok=True, parents=True)
        gitignore = Path(io_path) / ".gitignore"
        if not (gitignore.exists() and gitignore.is_file):
            gitignore.write_text("**\n")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Self:
        assert isinstance(X, pd.DataFrame), "X must be a pandas dataframe."
        assert isinstance(y, pd.Series), "y must be a pandas dataframe."

        target_name = str(y.name)
        if target_name in X.columns:
            raise ValueError(
                f"X already contains the target column {target_name!r}; pass features "
                "only, or PyGol will see two target columns and the label will leak "
                "into the background knowledge."
            )

        # Combine data for PyGol before converting y to numpy array
        combined_data = pd.concat([X, y], axis=1)

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if self.classes_.shape[0] != 2:
            raise ValueError(
                f"PyGolClassifier is binary; y has {self.classes_.shape[0]} classes: "
                f"{self.classes_.tolist()}"
            )
        pos_label = self.pos_label if self.pos_label is not None else self.classes_[-1]
        if pos_label not in self.classes_:
            raise ValueError(
                f"pos_label={pos_label!r} is not one of the labels in y: "
                f"{self.classes_.tolist()}"
            )
        neg_label = self.classes_[self.classes_ != pos_label][0]
        self._label_lookup_ = np.array(
            [neg_label, pos_label], dtype=self.classes_.dtype
        )
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

        program_name = "".join(random.Random().choices(string.ascii_lowercase, k=10))
        io_path = Path(self.io_path)
        self._make_io_folder(io_path)

        metadata_file = str(io_path / f"metadata_{program_name}.info")
        bk_file = str(io_path / f"train_BK_{program_name}.pl")

        # Give neutral names to example files, so that pos/neg can be assigned after
        # calling `prepare_examples`.
        class0_examples_file = str(io_path / f"train_examples_class0_{program_name}")
        class1_examples_file = str(io_path / f"train_examples_class1_{program_name}")
        positive_bottom_clause_file = str(
            io_path / f"train_positive_bottom_clause_{program_name}"
        )
        negative_bottom_clause_file = str(
            io_path / f"train_negative_bottom_clause_{program_name}"
        )

        prepare_logic_rules(
            combined_data,
            column_list=self.feature_names_in_,
            file_name=bk_file,
            meta_information=metadata_file,
            default_div=self.default_div,
            conditions=self.conditions or {},
        )

        # The `positive_example` and `negatve_example` in this function just point to
        # arbitrary classes for now.
        train_example_files: list[str] = prepare_examples(
            data=combined_data,
            target_column=target_name,
            meta_information=metadata_file,
            positive_example=class0_examples_file,
            negative_example=class1_examples_file,
        )

        # Assign the pos/neg roles from `pos_label` rather than from PyGol's label sort.
        # Everything downstream takes P and N as arguments, so this one swap is enough to
        # make the induced theory cover `pos_label`.

        # First, extract PyGol's own label-to-examples-file routing
        label_to_examples_file_map = self._pygol_example_files(
            metadata_file, target_name
        )
        # Check that pos/neg labels still match
        missing = {str(pos_label), str(neg_label)} - set(label_to_examples_file_map)
        if missing:
            raise RuntimeError(
                f"PyGol recorded example files for {sorted(label_to_examples_file_map)} in "
                f"{metadata_file}, which does not cover {sorted(missing)}."
            )
        # Correctly assign pos/neg example files
        positive_examples_file = label_to_examples_file_map[str(pos_label)]
        negative_examples_file = label_to_examples_file_map[str(neg_label)]

        if self.verbose:
            print(f"Inducing rules for {pos_label!r} against {neg_label!r}")

        constants = read_constants_meta_info(
            meta_information=metadata_file, user_input=self.user_input or []
        )

        # All code below now has pos/neg correctly assigned based on user-defined `pos_label`.
        # This is decided by the `positive_examples_file` and `negative_examples_file` derived above.

        # Saturation and learning are the only Prolog-touching steps of a fit, and they run
        # in a fresh process. That keeps this process's Prolog engine clean.
        learned = isolated_pygol_learn(
            bk_file=bk_file,
            constants=constants,
            positive_examples_file=positive_examples_file,
            negative_examples_file=negative_examples_file,
            positive_bottom_clause_file=positive_bottom_clause_file,
            negative_bottom_clause_file=negative_bottom_clause_file,
            tqdm_disable=self.tqdm_disable,
            learn_kwargs={
                "constant_set": self.constant_set or [],
                "meta_rule": self.meta_rule or [],
                "min_pos": self.min_pos,
                "max_neg": self.max_neg,
                "max_literals": self.max_literals,
                "exact_literals": self.exact_literals,
                "key_size": self.key_size or [],
                "distinct": self.distinct,
                "optimize": self.optimize,
                "verbose": self.verbose,
                "eval_fn": self.eval_fn,
                "reduce_bc": self.reduce_bc,
                "bc_count": self.bc_count,
                "set_chain": self.set_chain,
                "pi": self.pi,
                "recursive": self.recursive,
                "rule_noise_check": self.rule_noise_check,
            },
            timeout=self.learn_timeout,
        )

        train_p, train_n = learned["train_p"], learned["train_n"]

        theory: list[str] = learned["hypothesis"]

        self.target_name_ = target_name
        self.pos_label_ = pos_label
        self.neg_label_ = neg_label
        self.example_files_ = label_to_examples_file_map
        self.train_example_files_ = train_example_files
        self.program_name_ = program_name
        self.constants_ = constants
        self.train_p_ = train_p
        self.train_n_ = train_n
        self.theory_ = theory

        return self

    def _check_features(self, X: pd.DataFrame) -> None:
        """Refuse an X that lacks features the induced theory may refer to."""
        if hasattr(self, "feature_names_in_"):
            unseen = set(self.feature_names_in_) - set(X.columns)
            if unseen:
                raise ValueError(
                    "X is missing features seen during fit, which the induced "
                    f"theory may refer to: {sorted(unseen)}"
                )

    def _covered_rules(self, X: pd.DataFrame) -> dict[int, list[str]]:
        """
        Run the induced theory over `X` and record which rules covered which row.

        The shared half of `predict` and `rule_hits`: it writes the BK for `X` and
        asks PyGol which of the theory's rules fire on each example.

        Returns:
            `{row index: [rules that fired]}`, holding only the covered rows.
        """
        n = len(X)
        program_name = self.program_name_
        io_path = Path(self.io_path)
        self._make_io_folder(io_path)
        bk_file = str(io_path / f"predict_BK_{program_name}.pl")
        metadata_file = str(io_path / f"predict_meta_{program_name}.info")

        # Remove if it already exists
        Path(bk_file).unlink(missing_ok=True)
        Path(metadata_file).unlink(missing_ok=True)

        prepare_logic_rules(
            data=X,
            column_list=self.feature_names_in_,
            file_name=bk_file,
            meta_information=metadata_file,
            default_div=self.default_div,
            conditions=self.conditions or {},
        )

        # `analysis_theory_examples` consults the BK into the one global SWI engine, so
        # running it in a fresh process means there is no previous BK to leak.
        goals = [f"target(e_{i})." for i in range(n)]
        covered = isolated_analysis_theory_examples(self.theory_, bk_file, goals)

        # Order comes from the parsed index, not from dict order: `prepare_logic_rules`
        # names rows positionally, so row i is always example e_i.
        covered_rules = {
            int(EXAMPLE_ID.search(goal).group(1)): rules
            for goal, rules in covered.items()
        }

        # Optionally clean up files
        if self.clearup:
            self._clear_pygol_dir(io_path, program_name)
        return covered_rules

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "theory_")
        self._check_features(X)

        n = len(X)
        # Return all negative if there is no theory
        if not self.theory_:  # no rules induced -> all neg_label_
            self.covered_rules_ = {}
            return np.repeat(self._label_lookup_[0], n)

        # {row index -> rules that fired}, for inspecting why a lesion was called positive
        self.covered_rules_ = self._covered_rules(X)

        y_idx = np.zeros(n, dtype=int)
        y_idx[list(self.covered_rules_)] = 1
        return self._label_lookup_[y_idx]

    def rule_hits(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Which rule of the induced theory fires on which example.

        Args:
            X: Features, in the same form `fit` was given.

        Returns:
            A boolean frame indexed like `X`, one column per rule, numbered from 1
            so that column `n` holds `theory_[n - 1]`.
        """
        check_is_fitted(self, "theory_")
        self._check_features(X)

        if not self.theory_:
            # No rules to fire, so there is nothing to ask PyGol.
            return pd.DataFrame(index=X.index, columns=[], dtype=bool)

        # The rules come back as text through a spawned child, so match them on
        # normalised whitespace rather than identity. Identical clauses (which have
        # identical coverage by construction) collapse onto the first of them.
        columns = {}
        for number, rule in enumerate(self.theory_, start=1):
            columns.setdefault(" ".join(rule.split()), number)

        hits = np.zeros((len(X), len(self.theory_)), dtype=bool)
        for row, rules in self._covered_rules(X).items():
            for rule in rules:
                number = columns.get(" ".join(rule.split()))
                if number is None:
                    raise RuntimeError(
                        f"PyGol reported coverage by a rule that is not in the "
                        f"induced theory: {rule!r}"
                    )
                hits[row, number - 1] = True

        return pd.DataFrame(
            hits, index=X.index, columns=range(1, len(self.theory_) + 1)
        )

    @staticmethod
    def _clear_pygol_dir(io_path: Path, program_name: str) -> None:
        """Remove all files for the given program."""
        for path in io_path.iterdir():
            if path.is_file() and program_name in path.name:
                path.unlink()

    def get_theory(self) -> list[str]:
        return self.theory_


# ==== Extra bits used to evaluate theory in pure python ==== #

_BODY_LITERAL = re.compile(r"(\w+)\(A,\s*([^)]*)\)")
_BK_FACT = re.compile(r"^(\w+)\((e_\d+),\s*(.+)\)\.$")


def read_bk(bk_file: str | Path) -> dict[tuple[str, str], str]:
    """Parse a PyGol BK file into `{(predicate, example): value}`."""
    facts: dict[tuple[str, str], str] = {}
    for line in Path(bk_file).read_text().splitlines():
        m = _BK_FACT.match(line.strip())
        if m:
            facts[(m.group(1), m.group(2))] = m.group(3).strip()
    return facts


def parse_theory(theory: Sequence[str]) -> list[list[tuple[str, str]]]:
    """
    Parse rules into per-rule lists of `(predicate, value)` conditions.

    Raises:
        ValueError: A rule is not a conjunction of attribute-value literals of the form
            `predicate(A, value)` -- chained variables, invented predicates from `pi=True`
            or recursion cannot be evaluated here and are refused rather than silently
            mispredicted.
    """
    parsed = []
    for rule in theory:
        _, sep, body = rule.partition(":-")
        if not sep:
            raise ValueError(f"Rule has no body, cannot evaluate: {rule!r}")
        literals = _BODY_LITERAL.findall(body)
        if len(literals) != body.count("("):
            raise ValueError(
                f"Cannot evaluate rule {rule!r}: only attribute-value literals of the "
                "form predicate(A, value) are supported."
            )
        parsed.append([(p, v.strip()) for p, v in literals])
    return parsed


def theory_coverage(
    theory: Sequence[str], bk_file: str | Path, n_rows: int
) -> dict[int, list[str]]:
    """
    Evaluate a theory against a BK file in pure Python, with no Prolog involved.

    An independent oracle for `isolated_analysis_theory_examples`: it computes the same
    coverage by direct lookup, so the two disagreeing means something is wrong with the
    Prolog path rather than with the theory.

    Returns:
        `{row index: [rules that fired]}`, containing only covered rows.
    """
    facts = read_bk(bk_file)
    parsed = parse_theory(theory)

    covered: dict[int, list[str]] = {}
    for i in range(n_rows):
        fired = [
            theory[j]
            for j, body in enumerate(parsed)
            if all(facts.get((pred, f"e_{i}")) == value for pred, value in body)
        ]
        if fired:
            covered[i] = fired
    return covered
