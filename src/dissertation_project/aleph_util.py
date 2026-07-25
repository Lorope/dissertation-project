# mypy: ignore-errors
from typing import Self, Literal
from collections.abc import Sequence
import string
import random
import subprocess
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import accuracy_score
import pandas as pd
import time
from pathlib import Path

from dissertation_project.prolog_util import IsolatedProlog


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
        """Return a copy of data with a unique lesion_id identifier for Aleph facts.

        Reuses an existing lesion_id column if present (e.g. assigned upstream
        so that separate train/test splits share a consistent, globally-unique
        id); otherwise generates one from the positional index.
        """
        data = data.copy()
        if "lesion_id" not in data.columns:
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
            pathology = str(row["pathology"]).lower()

            facts = f"% {pathology} {lesion}\n"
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


class AlephClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        constructor: AlephConstructorCBISDDSM,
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
    ) -> None:
        self.constructor = constructor
        self.induce_type = induce_type
        self.io_path = Path(io_path)
        self.settings_dict = {
            "evalfn": evalfn,
            "search": search,
            "clauselength": clauselength,
            "verbosity": verbosity,
            "noise": noise,
            "minpos": minpos,
            "minscore": minscore,
            "minacc": minacc,
            "i": i,
            "m": m,
            "nodes": nodes,
        }

        self.io_path.mkdir(parents=True, exist_ok=True)

    def fit(self, X: list[str], y: Sequence[int]) -> Self:
        # Separate the pos and neg examples
        pos = [example for example, label in zip(X, y) if label == 1]
        neg = [example for example, label in zip(X, y) if label == 0]

        # Assign random string for program name
        program_name = "".join(random.choices(string.ascii_lowercase, k=10))

        train_filename = self.io_path / f"train_{program_name}.pl"
        theory_filename = self.io_path / f"theory_{program_name}.txt"
        self.constructor.construct_train_program(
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
                "-g",
                f"aleph:write_rules('{theory_filename}',{program_name})",
                "-t",
                "halt",
            ],
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - start_time
        if result.returncode != 0:
            raise RuntimeError(f"swipl exited with an error: {result.stderr!r}")

        print(f"Took {elapsed:.2f} seconds.")

        theory_list = self._parse_theory(theory_filename)

        theory = "\n".join(theory_list)

        self.theory_list = theory_list
        self.program_name = program_name
        self.theory_ = theory

        return self

    def predict(self, X: list[str]) -> Sequence[int]:
        check_is_fitted(self, "theory_")

        test_filename = self.io_path / f"test_{self.program_name}.pl"
        test_filename = self._get_unique_filename(test_filename)
        self.constructor.construct_test_program(
            examples=X, theory=self.theory_, filename=test_filename
        )

        predictions = []

        with IsolatedProlog(test_filename) as prolog:
            for example in X:
                predictions.append(
                    int(len(list(prolog.query(f"malignant({example})"))) > 0)
                )

        return predictions

    def score(self, X: list[str], y: Sequence[int]) -> float:
        preds = self.predict(X)
        return accuracy_score(y, preds)

    def get_theory(self) -> list[str]:
        return self.theory_list

    @staticmethod
    def _parse_theory(file: str | Path = "theory.txt") -> list[str]:
        """
        Convert output of aleph theory into a string.
        """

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
