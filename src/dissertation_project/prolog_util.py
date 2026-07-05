from multiprocessing import Process, Queue
from pyswip import Prolog


class IsolatedProlog:
    """Runs prolog processes in isolation via PySwip."""

    def __init__(self, pl_file):
        self.in_queue = Queue()
        self.out_queue = Queue()
        self.process = Process(
            # target=_prolog_worker,
            target=self._prolog_worker,
            args=(pl_file, self.in_queue, self.out_queue),
        )
        self.process.start()

        # wait until the worker signals it's ready
        response = self.out_queue.get()
        if response["status"] != "ready":
            raise RuntimeError("Prolog worker failed to start")

    def query(self, goal):
        """Send a goal and block until results come back."""
        self.in_queue.put(goal)
        response = self.out_queue.get()
        if response["status"] == "error":
            raise RuntimeError(f"Prolog error: {response['error']}")
        return response["results"]

    def close(self):
        """Shut down the worker process cleanly."""
        self.in_queue.put(None)  # send shutdown signal
        self.process.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @staticmethod
    def _prolog_worker(pl_file, in_queue, out_queue):
        """Long-running worker process. Handles goals one at a time until told to stop."""
        prolog = Prolog()
        prolog.consult(pl_file)
        out_queue.put({"status": "ready"})  # signal that we're loaded and ready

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
    with IsolatedProlog("test_with_theory.pl") as prolog:
        # query as many times as you like — same isolated process, same state
        print(prolog.query("malignant(p_01912)"))
        print(prolog.query("malignant(p_00007)"))

    # process is cleanly shut down here
    # start a completely fresh session whenever you like
    with IsolatedProlog("test.pl") as prolog:
        print(prolog.query("malignant(p_01912)"))
        print(prolog.query("malignant(p_00007)"))
