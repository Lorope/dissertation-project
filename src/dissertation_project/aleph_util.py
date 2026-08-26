# mypy: ignore-errors
import random
import string
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from dissertation_project.prolog_util import IsolatedProlog
from dissertation_project.rules import RuleCoverageMixin


class AlephConstructorCBISDDSM:
    # constructor contains the components (settings, mode declarations, determinations, type definitions, background knowledge, examples),
    # and logic to create a file
    # Also contains empty theory spot that can be filled in.

    _INIT_TEMPLATE = """
:- use_module(aleph).
:- aleph.
"""

    # All feature facts are attached straight to the lesion.
    _MODE_DECLARATIONS_HEAD = """
:- modeh(1, malignant(+lesion)).
"""

    # Clinical/breast-level mode declarations, attached directly to the lesion.
    # Only used when use_clinical is True.
    _CLINICAL_MODE_DECLARATIONS = """
:- modeb(1, breast_laterality(+lesion, #breast_laterality)).
:- modeb(1, breast_density(+lesion, #int)).
:- modeb(1, abnormality_type(+lesion, #abnormality_type)).
:- modeb(1, subtlety(+lesion, #int)).
:- modeb(1, image_view(+lesion, #image_view)).
:- modeb(*, calc_type(+lesion, #calc_type)).
:- modeb(*, calc_dist(+lesion, #calc_dist)).
:- modeb(*, mass_shape(+lesion, #mass_shape)).
:- modeb(*, mass_margins(+lesion, #mass_margins)).
"""

    DEFAULT_BREAST_FEATURES = ("breast_laterality", "breast_density")
    DEFAULT_LESION_FEATURES = (
        "subtlety",
        "image_view",
        "abnormality_type",
        "calc_type",
        "calc_dist",
        "mass_shape",
        "mass_margins",
    )
    # Subset of breast/lesion features declared as custom enumerated types in
    # mode declarations (as opposed to breast_density/subtlety, which use the
    # built-in #int type) and therefore need explicit type-definition facts.
    DEFAULT_TYPED_FEATURES = (
        "breast_laterality",
        "image_view",
        "abnormality_type",
        "calc_type",
        "calc_dist",
        "mass_shape",
        "mass_margins",
    )
    DEFAULT_HYPHENATED_FEATURES = (
        "calc_dist",
        "calc_type",
        "mass_shape",
        "mass_margins",
    )
    # Non-radiomics (clinical/breast) features. Only used in mode
    # declarations/determinations/facts when use_clinical is True.
    DEFAULT_CLINICAL_FEATURES = DEFAULT_BREAST_FEATURES + DEFAULT_LESION_FEATURES

    def __init__(
        self,
        init: str,
        # settings: str,
        mode_declarations: str,
        determinations: str,
        type_definitions: str,
        instance_data: dict[str, str],
    ) -> None:
        # instance_data is a dict where each key is an example that points to a string with the background knwledge for that example
        self.init = init
        # self.settings = settings
        self.mode_declarations = mode_declarations
        self.determinations = determinations
        self.type_definitions = type_definitions
        self.instance_data = instance_data

    @classmethod
    def from_dataframe(
        cls,
        data: pd.DataFrame,
        *,
        radiomics_cols: Sequence[str] | None = None,
        breast_features: Sequence[str] = DEFAULT_BREAST_FEATURES,
        lesion_features: Sequence[str] = DEFAULT_LESION_FEATURES,
        typed_features: Sequence[str] = DEFAULT_TYPED_FEATURES,
        hyphenated_features: Sequence[str] = DEFAULT_HYPHENATED_FEATURES,
        use_clinical: bool = False,
        init: str | None = None,
    ) -> Self:
        """
        Build an AlephConstructorCBISDDSM straight from the (binned) feature
        dataframe, deriving mode declarations, determinations, type
        definitions and instance data in one call instead of composing each
        component by hand.

        Each row of ``data`` is one lesion and becomes one Aleph example. Every
        feature is emitted as a fact directly on the lesion (there is no
        has_lesion/2 linking a patient to its lesions), so learned rules read
        ``malignant(A) :- <feature>(A, ...), ...`` where ``A`` is a lesion.

        Args:
            data: Dataframe including pathology, the (binned)
                categorical/radiomics feature columns, and optionally a
                lesion_id column (see _assign_aleph_ids).
            radiomics_cols: Radiomics feature columns to declare as
                lesion-level predicates. Auto-detected (columns containing
                "original") if None.
            breast_features: Breast-level feature columns (e.g. laterality,
                density). Emitted as facts directly on the lesion, only when
                use_clinical is True.
            lesion_features: Non-radiomics lesion-level feature columns,
                emitted alongside breast_features, only when use_clinical is
                True.
            typed_features: Subset of breast_features/lesion_features that
                are custom enumerated types needing explicit type-definition
                facts (as opposed to e.g. #int columns like breast_density).
                radiomics_cols always get type definitions.
            hyphenated_features: Columns whose values are hyphen-joined
                multi-labels, and so need splitting when generating type
                definitions/instance data.
            use_clinical: When True, the clinical/breast features
                (breast_features + lesion_features) are declared, determined
                and emitted as facts so Aleph can learn from them. When False
                (default) only the radiomics features are used, matching the
                RF/CatBoost baselines.
            init: Aleph init boilerplate. Defaults to _INIT_TEMPLATE.
        """
        if radiomics_cols is None:
            radiomics_cols = [c for c in data.columns if "original" in c]

        data = cls._assign_aleph_ids(data)

        clinical_features = (
            list(breast_features) + list(lesion_features) if use_clinical else []
        )
        clinical_features = [f for f in clinical_features if f in data.columns]
        lesion_fact_features = clinical_features + list(radiomics_cols)

        feature_configs = {
            feature: feature in hyphenated_features
            for feature in typed_features
            if feature in clinical_features
        }
        feature_configs.update({col: False for col in radiomics_cols})

        return cls(
            init=init if init is not None else cls._INIT_TEMPLATE,
            mode_declarations=cls._build_mode_declarations(
                radiomics_cols, use_clinical
            ),
            determinations=cls._build_determinations(radiomics_cols, use_clinical),
            type_definitions=cls._build_type_definitions(data, feature_configs),
            instance_data=cls._build_instance_data(data, lesion_fact_features),
        )

    @staticmethod
    def _assign_aleph_ids(data: pd.DataFrame) -> pd.DataFrame:
        """
        Return a copy of data with a unique lesion_id identifier for Aleph facts.

        Generates a lesion_id column from the positional index.
        """
        data = data.copy()
        data = data.reset_index(drop=True)
        data["lesion_id"] = "lesion_" + (data.index + 1).astype(str)
        return data

    @classmethod
    def _build_mode_declarations(
        cls, radiomics_cols: Sequence[str], use_clinical: bool
    ) -> str:
        mode_declarations = cls._MODE_DECLARATIONS_HEAD
        if use_clinical:
            mode_declarations += cls._CLINICAL_MODE_DECLARATIONS
        for col in radiomics_cols:
            mode_declarations += f"\n:- modeb(1, {col}(+lesion, #{col}))."
        return mode_declarations

    @classmethod
    def _build_determinations(
        cls, radiomics_cols: Sequence[str], use_clinical: bool
    ) -> str:
        determinations = "\n"
        if use_clinical:
            for feature in cls.DEFAULT_CLINICAL_FEATURES:
                determinations += f":- determination(malignant/1, {feature}/2).\n"
        for col in radiomics_cols:
            determinations += f":- determination(malignant/1, {col}/2).\n"
        return determinations

    @staticmethod
    def _feature_type_facts(
        data: pd.DataFrame, feature_name: str, hyphenated: bool = False
    ) -> str:
        """Generate type-definition facts for every unique value of a feature."""
        feat_col = data[feature_name].dropna()
        unique_vals = set(feat_col)
        if hyphenated:
            unique_vals = {val for h_val in unique_vals for val in h_val.split("-")}

        s = ""
        for i, val in enumerate(unique_vals, start=1):
            # Break up each line after 3 values for readability
            if (i != 1) and ((i - 1) % 3 == 0):
                s += "\n"
            s += f"{feature_name}({val.lower()}).  "

        s += "\n\n"
        return s

    @classmethod
    def _build_type_definitions(
        cls, data: pd.DataFrame, feature_configs: dict[str, bool]
    ) -> str:
        type_definitions = "\n% type definitions\n"
        for feature_name, hyphenated in feature_configs.items():
            type_definitions += cls._feature_type_facts(data, feature_name, hyphenated)
        return type_definitions

    @staticmethod
    def _build_instance_data(
        data: pd.DataFrame,
        lesion_features: Sequence[str],
    ) -> dict[str, str]:
        instance_data = {}

        for _, row in data.iterrows():
            lesion = row["lesion_id"]
            facts = f"%{lesion}\n"
            for feature in lesion_features:
                vals = str(row[feature]).lower().split("-")
                for val in vals:
                    if val == "nan":
                        continue
                    facts += f"{feature}({lesion}, {val}).\n"

            instance_data[lesion] = facts + "\n"

        return instance_data

    def _compose_background_knowledge(self, examples: list[str]) -> str:
        selected_instance_data = [self.instance_data[e] for e in examples]
        selected_instance_data_string = "\n".join(selected_instance_data)

        background_knowledge = "\n".join(
            [
                ":- begin_bg.",
                self.type_definitions,
                "\n",
                selected_instance_data_string,
                ":- end_bg.",
            ]
        )
        return background_knowledge

    def _compose_examples(
        self, pos_examples: list[str], neg_examples: list[str]
    ) -> str:
        examples_string = "\n".join(
            [":- begin_in_pos."]
            + [f"malignant({e})." for e in pos_examples]
            + [":- end_in_pos."]
            + [":- begin_in_neg."]
            + [f"malignant({e})." for e in neg_examples]
            + [":- end_in_neg."]
        )
        return examples_string

    def _compose_settings(
        self, settings_dict: dict[str, str | int | float | None]
    ) -> str:
        settings_string = "\n".join(
            ["% Settings"]
            + [
                f":- aleph_set({setting}, {val})."
                for setting, val in settings_dict.items()
                if val is not None
            ]
        )

        return settings_string

    def construct_train_program(
        self,
        pos_examples: list[str],
        neg_examples: list[str],
        settings_dict: dict[str, str | int | float | None],
        filename: str | Path = "train.pl",
    ) -> None:
        # Pass examples if you only want specific examples, and only their corresponding background knowledge

        # Make a file from the components
        settings = self._compose_settings(settings_dict)

        examples = pos_examples + neg_examples
        background_knowledge = self._compose_background_knowledge(examples)
        examples_string = self._compose_examples(pos_examples, neg_examples)

        # Gether the full program in one string
        full_program = "\n".join(
            [
                self.init,
                settings,
                self.mode_declarations,
                self.determinations,
                background_knowledge,
                examples_string,
            ]
        )

        # Write program to file
        with open(filename, "w") as file:
            file.write(full_program)
        return

    def construct_test_program(
        self, examples: list[str], theory: str, filename: str | Path = "test.pl"
    ) -> None:
        # Here, don't include the actual examples. Only include their corresponding ground facts

        background_knowledge = self._compose_background_knowledge(examples)
        full_program = "\n".join(
            [
                self.init,
                "\n:- dynamic malignant/1.\n",
                theory,
                background_knowledge,
            ]
        )

        # Write program to file
        with open(filename, "w") as file:
            file.write(full_program)
        return


class AlephClassifier(RuleCoverageMixin, ClassifierMixin, BaseEstimator):
    """
    Scikit-learn classifier that induces a Prolog theory with Aleph.

    Takes as input a feature dataframe (one binned lesion per row).

    Args:
        io_path: Directory the generated train/test/theory files go in.
        radiomics_cols: Radiomics feature columns, passed through to
            AlephConstructorCBISDDSM.from_dataframe (auto-detected if None).
        use_clinical: Whether clinical/breast features are learned from, also
            passed through to from_dataframe.
        pos_label: The label in y treated as the positive (malignant) class.
            Defaults to the larger of the two labels, i.e. 1 for {0, 1} and
            "MALIGNANT" for {"BENIGN", "MALIGNANT"}.
        verbose: Whether to print induction timing.
    """

    def __init__(
        self,
        *,
        io_path: str | Path = "aleph",
        induce_type: Literal[
            "induce", "induce_cover", "induce_max"
        ] = "induce",  # induce_max or induce_cover are other options
        evalfn: Literal[
            "accuracy",
            "auto_m",
            "compression",
            "coverage",
            "entropy",
            "gini",
            "laplace",
            "mestimate",
            "pbayes",
            "posonly",
            "wracc",
        ] = "coverage",
        search: Literal[
            "bf", "df", "heuristic", "ibs", "id"
        ] = "bf",  # TODO implement rls maybe
        clauselength: int = 4,
        verbosity: int = 1,
        noise: int = 0,
        minpos: int = 1,
        minscore: float | str = "-inf",
        minacc: float = 0,
        i: int = 2,
        m: float | None = None,
        nodes: int | None = None,
        samplesize: int = 0,
        caching: Literal["true", "false"] = "false",
        cache_clauselength: int | None = None,
        lazy_negs: Literal["true", "false"] = "false",
        radiomics_cols: Sequence[str] | None = None,
        use_clinical: bool = False,
        pos_label: object | None = None,
        verbose: bool = True,
        clearup: bool = True,
    ) -> None:
        # Set the params directly to suit sklearn conventions
        self.io_path = io_path
        self.induce_type = induce_type
        self.evalfn = evalfn
        self.search = search
        self.clauselength = clauselength
        self.verbosity = verbosity
        self.noise = noise
        self.minpos = minpos
        self.minscore = minscore
        self.minacc = minacc
        self.i = i
        self.m = m
        self.nodes = nodes
        self.samplesize = samplesize
        self.caching = caching
        self.cache_clauselength = (
            cache_clauselength if cache_clauselength else clauselength
        )
        self.lazy_negs = lazy_negs
        self.radiomics_cols = radiomics_cols
        self.use_clinical = use_clinical
        self.pos_label = pos_label
        self.verbose = verbose
        self.clearup = clearup

    @property
    def settings_dict(self) -> dict[str, str | int | float | None]:
        """The aleph_set settings, assembled from the individual params."""
        return {
            "evalfn": self.evalfn,
            "search": self.search,
            "clauselength": self.clauselength,
            "verbosity": self.verbosity,
            "noise": self.noise,
            "minpos": self.minpos,
            "minscore": self.minscore,
            "minacc": self.minacc,
            "i": self.i,
            "m": self.m,
            "nodes": self.nodes,
        }

    def _prepare(self, X: pd.DataFrame) -> tuple[list[str], AlephConstructorCBISDDSM]:
        """
        Transform X into (example ids, constructor).

        IDs (lesion IDs) are local to the program.
        """
        data = AlephConstructorCBISDDSM._assign_aleph_ids(X)
        radiomics_cols = self.radiomics_cols
        if radiomics_cols is not None:
            # Upstream feature selection drops columns, so select only
            # the radiomics features that actually reached this point.
            radiomics_cols = [c for c in radiomics_cols if c in data.columns]
        constructor = AlephConstructorCBISDDSM.from_dataframe(
            data,
            radiomics_cols=radiomics_cols,
            use_clinical=self.use_clinical,
        )
        return data["lesion_id"].to_list(), constructor

    def fit(self, X: pd.DataFrame, y: Sequence[object]) -> Self:
        examples, constructor = self._prepare(X)

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if self.classes_.shape[0] != 2:
            raise ValueError(
                f"AlephClassifier is binary; y has {self.classes_.shape[0]} classes: "
                f"{self.classes_.tolist()}"
            )

        pos_label = self.pos_label if self.pos_label is not None else self.classes_[-1]
        if pos_label not in self.classes_:
            raise ValueError(
                f"pos_label={pos_label!r} is not one of the labels in y: "
                f"{self.classes_.tolist()}"
            )
        neg_label = self.classes_[self.classes_ != pos_label][0]
        # Indexed by the 0/1 Aleph outcome to recover the caller's own labels.
        self._label_lookup_ = np.array(
            [neg_label, pos_label], dtype=self.classes_.dtype
        )

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

        # Separate the pos and neg examples
        pos = [example for example, label in zip(examples, y) if label == pos_label]
        neg = [example for example, label in zip(examples, y) if label != pos_label]

        # Assign random string for program name
        program_name = "".join(random.choices(string.ascii_lowercase, k=10))

        io_path = Path(self.io_path)
        io_path.mkdir(parents=True, exist_ok=True)
        self._copy_aleph(io_path)
        train_filename = io_path / f"train_{program_name}.pl"
        theory_filename = io_path / f"theory_{program_name}.txt"
        constructor.construct_train_program(
            pos, neg, settings_dict=self.settings_dict, filename=train_filename
        )

        induce_command = f"{self.induce_type}({program_name})"

        start_time = time.perf_counter()
        result = subprocess.run(
            [
                "swipl",
                "-l",
                train_filename,
                "-g",
                induce_command,
                # Guard against write_rules failing
                "-g",
                f"(aleph:write_rules('{theory_filename}',{program_name}) -> true ; true)",
                "-t",
                "halt",
            ],
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - start_time
        if result.returncode != 0:
            raise RuntimeError(f"swipl exited with an error: {result.stderr!r}")

        if self.verbose:
            print(f"Took {elapsed:.2f} seconds.")

        theory_list = self._parse_theory(theory_filename)

        theory = "\n".join(theory_list)

        self.theory_list_ = theory_list
        self.program_name_ = program_name
        self.theory_ = theory
        self.n_rules_ = len(theory_list)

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

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "theory_")
        examples, constructor = self._prepare(X)

        self._check_features(X)

        io_path = Path(self.io_path)
        program_name = self.program_name_
        test_filename = io_path / f"test_{program_name}.pl"
        test_filename = self._get_unique_filename(test_filename)
        constructor.construct_test_program(
            examples=examples, theory=self.theory_, filename=test_filename
        )

        predictions = []

        with IsolatedProlog(test_filename) as prolog:
            for example in examples:
                predictions.append(
                    int(len(list(prolog.query(f"malignant({example})"))) > 0)
                )

        # Optionally clean up files
        if self.clearup:
            self._clear_aleph_dir(io_path, program_name)

        # Map Aleph's 0/1 outcome back onto the caller's own class labels.
        return self._label_lookup_[np.asarray(predictions, dtype=int)]

    def rule_hits(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Which clause of the induced theory fires on which example.

        Writes the same test program `predict` would, then asks Prolog per example
        which clauses of `malignant/1` succeed on it. `test.pl` declares the
        predicate dynamic, so its clauses can be enumerated at runtime.

        Args:
            X: Binned features, in the same form `fit` was given.

        Returns:
            A boolean frame indexed like `X`, one column per rule, numbered from 1
            so that column `n` holds `theory_list_[n - 1]`.
        """
        check_is_fitted(self, "theory_")
        self._check_features(X)

        if self.n_rules_ == 0:
            # No clauses to enumerate, so nothing for Prolog to do.
            return pd.DataFrame(index=X.index, columns=[], dtype=bool)

        examples, constructor = self._prepare(X)

        io_path = Path(self.io_path)
        io_path.mkdir(parents=True, exist_ok=True)
        self._copy_aleph(io_path)
        # Named after the program so a later `clearup` sweeps it up too.
        program = self._get_unique_filename(
            io_path / f"coverage_{self.program_name_}.pl"
        )
        constructor.construct_test_program(
            examples=examples, theory=self.theory_, filename=program
        )

        hits = np.zeros((len(examples), self.n_rules_), dtype=bool)
        try:
            with IsolatedProlog(program) as prolog:
                for row, example in enumerate(examples):
                    # nth_clause/3 enumerates clause refs without unifying the head.
                    # clause/3 then binds the clause's head variable to this lesion.
                    # once/1 stops a body with several solutions yielding duplicate
                    # indices, and catch/3 turns a rule over an absent predicate into
                    # a plain failure.
                    goal = (
                        f"findall(I, (nth_clause(malignant(_), I, Ref), "
                        f"clause(malignant({example}), B, Ref), "
                        f"once(catch(B, _, fail))), Is)"
                    )
                    results = prolog.query(goal)
                    for rule_number in results[0]["Is"] if results else []:
                        hits[row, rule_number - 1] = True
        finally:
            if self.clearup:
                program.unlink(missing_ok=True)

        return pd.DataFrame(hits, index=X.index, columns=range(1, self.n_rules_ + 1))

    def get_theory(self) -> list[str]:
        return self.theory_list_

    @staticmethod
    def _parse_theory(file: str | Path = "theory.txt") -> list[str]:
        """
        Convert output of aleph theory into a string.

        A missing file means induce produced no rules at all, so write_rules
        never wrote one: that is an empty theory, not an error.
        """
        if not Path(file).is_file():
            return []

        theory_list = []
        buffer = ""
        with open(file, "r") as f:
            for line in f:
                line = line.strip()
                buffer += line
                if line.endswith("."):
                    theory_list.append(buffer)
                    buffer = ""
        return theory_list

    @staticmethod
    def _get_unique_filename(filename: str | Path) -> Path:
        path = Path(filename)

        if not path.exists():
            return path

        stem = path.stem
        suffix = path.suffix
        n = 1

        while path.exists():
            path = path.with_name(f"{stem}_{n}{suffix}")
            n += 1

        return path

    @staticmethod
    def _copy_aleph(io_path: Path) -> None:
        src = Path("aleph.pl")
        dst = io_path / "aleph.pl"
        if not dst.is_file():
            dst.write_bytes(src.read_bytes())

    @staticmethod
    def _clear_aleph_dir(io_path: Path, program_name: str) -> None:
        """Remove all files for the given program."""
        for path in io_path.iterdir():
            if path.is_file() and program_name in path.name:
                path.unlink()
