"""Development-only MK campaign lock with heartbeat and fair handoff."""
import contextlib,fcntl,time,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

@contextlib.contextmanager
def heavy(label):
 with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
  started=time.monotonic();stop=threading.Event()
  print(f'Waiting for shared compute: {label}',flush=True)
  def heartbeat():
   while not stop.wait(30):print(f'Waiting for shared compute: {label}, {time.monotonic()-started:.0f}s',flush=True)
  watcher=threading.Thread(target=heartbeat,daemon=True);watcher.start()
  try:fcntl.flock(lock,fcntl.LOCK_EX)
  finally:stop.set();watcher.join()
  print(f'Acquired compute: {label}',flush=True)
  try:yield
  finally:fcntl.flock(lock,fcntl.LOCK_UN)
 time.sleep(2)
