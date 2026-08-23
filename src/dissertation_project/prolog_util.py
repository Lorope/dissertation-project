# mypy: ignore-errors
import multiprocessing
import subprocess
from multiprocessing import Queue
from pathlib import Path
from typing import Any

# Use fork for compatibility with loky (sklearn parallelism)
# TODO change back to spawn to avoid leakage, and use different parallelism backend.
_mp_context = multiprocessing.get_context("fork")


class IsolatedProlog:
    """Runs prolog processes in isolation via PySwip."""

    def __init__(self, pl_file: str | Path) -> None:
        self.in_queue: Queue = _mp_context.Queue()
        self.out_queue: Queue = _mp_context.Queue()
        self.process = _mp_context.Process(
            target=self._prolog_worker,
            args=(str(pl_file), self.in_queue, self.out_queue),
        )
        self.process.start()

        # wait until the worker signals it's ready
        response = self.out_queue.get()
        if response["status"] == "consult_error":
            self.process.join()  # clean up the dead process
            raise RuntimeError(f"Prolog consult failed: {response['error']}")
        if response["status"] != "ready":
            self.process.join()
            raise RuntimeError("Prolog worker failed to start")

    def query(self, goal: str) -> list[Any]:
        """Send a goal and block until results come back."""
        self.in_queue.put(goal)
        response = self.out_queue.get()
        if response["status"] == "error":
            raise RuntimeError(f"Prolog error: {response['error']}")
        return response["results"]

    def close(self) -> None:
        """Shut down the worker process cleanly."""
        self.in_queue.put(None)  # send shutdown signal
        self.process.join()

    def __enter__(self) -> None:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @staticmethod
    def _prolog_worker(pl_file: str, in_queue: Queue, out_queue: Queue) -> None:
        """Long-running worker process. Handles goals one at a time until told to stop."""
        # Import pyswip here only to avoid clash with janus if imported at module level
        from pyswip import Prolog

        prolog = Prolog()
        # result = prolog.consult(pl_file, catcherrors=True)
        # if result is not None:
        #     raise RuntimeError(result)

        try:
            result = prolog.consult(pl_file, catcherrors=True)
            if result is not None:
                out_queue.put({"status": "consult_error", "error": str(result)})
                return  # exit the worker cleanly
        except Exception as e:
            out_queue.put({"status": "consult_error", "error": str(e)})
            return

        out_queue.put({"status": "ready"})  # signal that it's loaded and ready

        while True:
            goal = in_queue.get()

            if goal is None:  # shutdown signal
                break

            try:
                results = list(prolog.query(goal))
                out_queue.put({"status": "ok", "results": results})
            except Exception as e:
                out_queue.put({"status": "error", "error": str(e)})


if __name__ == "__main__":
    result = subprocess.run(
        [
            "swipl",
            "-l",
            "train.pl",
            "-g",
            "induce(myprogram)",
            "-g",
            "aleph:write_rules('theory_train.txt',myprogram)",
            "-t",
            "halt",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("swipl exited with an error")

    # with IsolatedProlog("train.pl") as prolog:
    #     prolog.query("induce(myprogram)")
    #     prolog.query("aleph:write_rules('theory_train.txt',myprogram)")
    #     print(prolog.query("malignant(p_01912)"))
    #     print(prolog.query("malignant(p_00007)"))

    with IsolatedProlog("test.pl") as prolog:
        # query as many times as you like — same isolated process, same state
        print(prolog.query("malignant(p_01912)"))
        print(prolog.query("malignant(p_00007)"))

    # process is cleanly shut down here
    # start a completely fresh session whenever you like
