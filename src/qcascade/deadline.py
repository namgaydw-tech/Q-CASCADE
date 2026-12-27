"""Process-isolated search with a bounded result-admission interval."""

from dataclasses import dataclass
from multiprocessing import get_context
import time

import psutil


@dataclass(frozen=True)
class SearchReceipt:
    elapsed: float
    killed: bool
    events: list
    selected: int
    cpu_seconds: float


def _serve(pipe, initialize, execute, options):
    try:
        resource = initialize(*options)
        pipe.send(('ready', None))
        while True:
            message = pipe.recv()
            if message is None:
                return
            payload, due = message
            execute(resource, payload, due, pipe.send)
            pipe.send(('done', None))
    except EOFError:
        return
    except Exception as error:
        pipe.send(('error', f'{type(error).__name__}: {error}'))
    finally:
        pipe.close()


class DeadlineWorker:
    """Prewarm a worker. Terminate outstanding work at the first missed cap.

    Only compact control messages cross the pipe inside the timed interval.
    A previously admitted candidate survives interruption of later work.
    Process startup and termination latency are reported separately from work.
    """

    def __init__(self, initialize, execute, *options):
        self.initialize, self.execute, self.options = initialize, execute, options
        self.process = self.pipe = None
        self.setup_seconds = 0.
        self.cleanup_seconds = 0.

    def start(self):
        if self.process is not None:
            return
        start = time.perf_counter()
        ctx = get_context('spawn')
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(child, self.initialize, self.execute, self.options))
        self.process.start()
        child.close()
        try:
            if not self.pipe.poll(120):
                raise TimeoutError('worker setup timed out')
            tag, payload = self.pipe.recv()
            if tag != 'ready':
                raise RuntimeError(payload)
        except (RuntimeError, TimeoutError, EOFError):
            self.close(force=True)
            raise
        self.setup_seconds += time.perf_counter()-start

    def search(self, payload, seconds):
        if seconds <= 0:
            raise ValueError('search allowance must be positive')
        self.start()
        process = psutil.Process(self.process.pid)
        def cpu_total():
            usage = process.cpu_times()
            return usage.user+usage.system
        cpu_start = cpu_total()
        start = time.perf_counter()
        due = start+seconds
        self.pipe.send((payload, due))
        records = []
        selection = 0
        finished = False
        try:
            while (remaining := due-time.perf_counter()) > 0 and self.pipe.poll(remaining):
                tag, data = self.pipe.recv()
                received = time.perf_counter()
                if received > due:
                    break
                if tag == 'done':
                    finished = True
                    break
                if tag == 'error':
                    raise RuntimeError(data)
                if tag == 'selected':
                    selection = data
                records.append(dict(event=tag, value=data, elapsed=received-start))
        except (EOFError, RuntimeError):
            self.close(force=True)
            raise
        elapsed = time.perf_counter()-start
        cpu_seconds = cpu_total()-cpu_start
        if not finished:
            self.close(force=True)
        return SearchReceipt(elapsed, not finished, records, selection, cpu_seconds)

    def close(self, force=False):
        if self.process is None:
            return
        start = time.perf_counter()
        if not force and self.process.is_alive():
            self.pipe.send(None)
            self.process.join(.25)
        if self.process.is_alive():
            self.process.kill()
        self.process.join()
        self.pipe.close()
        self.process.close()
        self.pipe = self.process = None
        self.cleanup_seconds += time.perf_counter()-start
