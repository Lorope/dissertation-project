# mypy: ignore-errors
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
