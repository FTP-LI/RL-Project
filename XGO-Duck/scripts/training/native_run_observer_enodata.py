"""Retry transient WSL ENODATA while retaining the native observer's health checks."""

import errno
import time

import native_run_observer as observer
from native_run_observer_bounded import bounded_publish


WAIT_SECONDS = .5
POLL_SECONDS = .025


def retry_empty_data(operation, *args, **kwargs):
    deadline = time.monotonic()+WAIT_SECONDS
    while True:
        try:
            return operation(*args, **kwargs)
        except OSError as error:
            remaining = deadline-time.monotonic()
            if error.errno!=errno.ENODATA or remaining<=0:
                raise
            time.sleep(min(POLL_SECONDS, remaining))


def main():
    def publish(*args):
        return retry_empty_data(bounded_publish, *args)

    observer.publish = publish
    return observer.main()


if __name__=='__main__':
    raise SystemExit(main())
