from nn import Ops


def _disable_c_backend(monkeypatch):
    monkeypatch.setattr(Ops, "_get_lib", classmethod(lambda cls: None))
