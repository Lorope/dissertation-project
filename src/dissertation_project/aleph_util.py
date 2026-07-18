# mypy: ignore-errors
from collections import defaultdict
from typing import Self, Sequence, Literal
import subprocess
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.metrics import accuracy_score
import pandas as pd
import time

from dissertation_project.prolog_util import IsolatedProlog


class AlephConstructorCBISDDSM:
    # constructor contains the components (settings, mode declarations, determinations, type definitions, background knowledge, examples),
    # and logic to create a file
    # Also contains empty theory spot that can be filled in.

    _INIT_TEMPLATE = """
:- use_module(aleph).
:- aleph.
"""

    _MODE_DECLARATIONS_TEMPLATE = """
:- modeh(1, malignant(+patient)).

%:- modeb(1, has_breast(+patient, -breast)).
:- modeb(2, has_breast(+patient, -breast)).
:- modeb(1, breast_laterality(+breast, #breast_laterality)).
:- modeb(1, breast_density(+breast, #int)).

:- modeb(*, has_lesion(+breast, -lesion)).
:- modeb(1, abnormality_type(+lesion, #abnormality_type)).
:- modeb(1, subtlety(+lesion, #int)).
:- modeb(1, image_view(+lesion, #image_view)).
:- modeb(*, calc_type(+lesion, #calc_type)).
:- modeb(*, calc_dist(+lesion, #calc_dist)).
:- modeb(*, mass_shape(+lesion, #mass_shape)).
:- modeb(*, mass_margins(+lesion, #mass_margins)).
"""

    _DETERMINATIONS_TEMPLATE = """
:- determination(malignant/1, has_breast/2).
:- determination(malignant/1, has_lesion/2).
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
        init: str | None = None,
    ) -> Self:
        """
        Build an AlephConstructorCBISDDSM straight from the (binned) feature
        dataframe, deriving mode declarations, determinations, type
        definitions and instance data in one call instead of composing each
        component by hand.

        Args:
            data: Dataframe including patient_id, pathology, and the
                (binned) categorical/radiomics feature columns.
            radiomics_cols: Radiomics feature columns to declare as
                lesion-level predicates. Auto-detected (columns containing
                "original") if None.
            breast_features: Breast-level feature columns (used for
                instance-data facts).
            lesion_features: Lesion-level feature columns (used for
                instance-data facts; radiomics_cols are appended
                automatically).
            typed_features: Subset of breast_features/lesion_features that
                are custom enumerated types needing explicit type-definition
                facts (as opposed to e.g. #int columns like breast_density).
                radiomics_cols always get type definitions.
            hyphenated_features: Columns whose values are hyphen-joined
                multi-labels, and so need splitting when generating type
                definitions/instance data.
            init: Aleph init boilerplate. Defaults to _INIT_TEMPLATE.
        """
        if radiomics_cols is None:
            radiomics_cols = [c for c in data.columns if "original" in c]

        data = cls._assign_aleph_ids(data)

        feature_configs = {
            feature: feature in hyphenated_features for feature in typed_features
        }
        feature_configs.update({col: False for col in radiomics_cols})

        return cls(
            init=init if init is not None else cls._INIT_TEMPLATE,
            mode_declarations=cls._build_mode_declarations(radiomics_cols),
            determinations=cls._build_determinations(radiomics_cols),
            type_definitions=cls._build_type_definitions(data, feature_configs),
            instance_data=cls._build_instance_data(
                data, breast_features, list(lesion_features) + list(radiomics_cols)
            ),
        )

    @staticmethod
    def _assign_aleph_ids(data: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of data with breast_id/lesion_id identifiers for Aleph facts."""
        data = data.copy()
        data["breast_id"] = "breast_" + (
            data.groupby(["patient_id", "breast_laterality"]).ngroup() + 1
        ).astype(str)
        data["lesion_id"] = "lesion_" + (data.index + 1).astype(str)
        return data

    @classmethod
    def _build_mode_declarations(cls, radiomics_cols: Sequence[str]) -> str:
        mode_declarations = cls._MODE_DECLARATIONS_TEMPLATE
        for col in radiomics_cols:
            mode_declarations += f"\n:- modeb(1, {col}(+lesion, #{col}))."
        return mode_declarations

    @classmethod
    def _build_determinations(cls, radiomics_cols: Sequence[str]) -> str:
        determinations = cls._DETERMINATIONS_TEMPLATE
        for col in radiomics_cols:
            determinations += f"\n:- determination(malignant/1, {col}/2)."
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

        s = str()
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
        breast_features: Sequence[str],
        lesion_features: Sequence[str],
    ) -> dict[str, str]:
        instance_data = defaultdict(str)
        for patient in data["patient_id"].unique():
            patient_key = patient.lower()

            patient_data = data[data["patient_id"] == patient].reset_index()
            # Pathology is consistent for each patient
            pathology = str(patient_data.loc[0, "pathology"]).lower()
            instance_data[patient_key] += f"% {pathology} patient {patient}\n"

            for breast in patient_data["breast_id"].unique():
                breast_data = data[data["breast_id"] == breast].reset_index()

                instance_data[patient_key] += (
                    f"has_breast({patient.lower()}, {breast}).\n"
                )
                for bf in breast_features:
                    val = str(breast_data.loc[0, bf]).lower()
                    instance_data[patient_key] += f"{bf}({breast}, {val}).\n"

                for lesion in patient_data["lesion_id"].unique():
                    lesion_data = data[data["lesion_id"] == lesion].reset_index()

                    instance_data[patient_key] += (
                        f"has_lesion({breast.lower()}, {lesion}).\n"
                    )
                    for lf in lesion_features:
                        vals = str(lesion_data.loc[0, lf]).lower().split("-")
                        for val in vals:
                            if val == "nan":
                                continue
                            instance_data[patient_key] += f"{lf}({lesion}, {val}).\n"

            instance_data[patient_key] += "\n"

        return dict(instance_data)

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
        filename: str = "train.pl",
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
        self, examples: list[str], theory: str, filename: str = "test.pl"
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
        i: int = 2,
        m: float | None = None,
        nodes: int | None = None,
    ) -> None:
        self.constructor = constructor
        self.induce_type = induce_type
        # self.evalfn = evalfn
        # self.search = search
        # self.clauselength = clauselength
        # self.verbosity = verbosity
        # self.noise = noise
        # self.minpos = minpos
        # self.minscore = minscore
        # self.i = i

        self.settings_dict = {
            "evalfn": evalfn,
            "search": search,
            "clauselength": clauselength,
            "verbosity": verbosity,
            "noise": noise,
            "minpos": minpos,
            "minscore": minscore,
            "i": i,
            "m": m,
            "nodes": nodes,
        }

    def fit(self, X: pd.DataFrame, y: Sequence[int]) -> Self:
        # Separate the pos and neg examples
        pos = [example for example, label in zip(X, y) if label == 1]
        neg = [example for example, label in zip(X, y) if label == 0]

        train_filename = "train.pl"
        theory_filename = "theory.txt"
        self.constructor.construct_train_program(
            pos, neg, settings_dict=self.settings_dict, filename=train_filename
        )

        induce_command = f"{self.induce_type}(myprogram)"

        start_time = time.perf_counter()
        result = subprocess.run(
            [
                "swipl",
                "-l",
                train_filename,
                "-g",
                induce_command,
                "-g",
                f"aleph:write_rules('{theory_filename}',myprogram)",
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

        theory_list = self._parse_theory()

        theory = "\n".join(theory_list)

        self.theory_list = theory_list
        self.theory_ = theory

        return self

    def predict(self, X: pd.DataFrame) -> Sequence[int]:
        check_is_fitted(self, "theory_")

        test_filename = "test.pl"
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

    def score(self, X: pd.DataFrame, y: Sequence[int]) -> float:
        preds = self.predict(X)
        return accuracy_score(y, preds)

    def get_theory(self) -> list[str]:
        return self.theory_list

    @staticmethod
    def _parse_theory(file: str = "theory.txt") -> list[str]:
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
