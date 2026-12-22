import signal

import pytest

from lingua.distributed import init_signal_handler


def _handler(signum, frame):
    pass


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="SIGUSR2 is POSIX only")
def test_init_signal_handler_registers_sigusr2():
    previous = signal.getsignal(signal.SIGUSR2)
    try:
        init_signal_handler(_handler)
        assert signal.getsignal(signal.SIGUSR2) is _handler
    finally:
        signal.signal(signal.SIGUSR2, previous)


def test_init_signal_handler_without_sigusr2(monkeypatch):
    # Windows: the signal module has no SIGUSR2 attribute (issue #18).
    registered = []
    monkeypatch.delattr(signal, "SIGUSR2", raising=False)
    monkeypatch.setattr(signal, "signal", lambda *args: registered.append(args))

    init_signal_handler(_handler)

    assert registered == []
