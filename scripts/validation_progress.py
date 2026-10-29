"""Health output during long JAX compilation/evaluation phases."""
from contextlib import contextmanager
import threading,time


@contextmanager
def progress(label):
    done=threading.Event();start=time.monotonic()
    def report():
        while not done.wait(15):print(f'{label}: compiling/evaluating, {time.monotonic()-start:.0f}s elapsed; completed stages remain checkpointed',flush=True)
    thread=threading.Thread(target=report,daemon=True);thread.start()
    try:yield
    finally:done.set();thread.join()
