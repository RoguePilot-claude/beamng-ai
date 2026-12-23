"""Run a program, and once FLAG exists deliver SIGNAL while a finalizer is running (where Python
throws exceptions away). python inject.py KIND SIGNAL FLAG program.py [args]
KIND: response = HTTPResponse finalizer, object = another object's __del__, weakref = a weakref callback."""
import http.client, io, os, runpy, signal, sys, threading, weakref

kind, signum, flag = sys.argv[1], getattr(signal, sys.argv[2]), sys.argv[3]
fired = []


def fire(*_):
    if not fired and os.path.exists(flag) and threading.current_thread() is threading.main_thread():
        fired.append(1)
        os.write(1, b"BENCH fired\n")
        signal.raise_signal(signum)     # the handler runs here, inside the finalizer
        for _ in range(100):
            pass


if kind == "response":
    def finalize(self):
        fire()
        io.IOBase.__del__(self)
    http.client.HTTPResponse.__del__ = finalize
else:
    class Thing:
        pass
    if kind == "object":
        Thing.__del__ = fire
    request = http.client.HTTPConnection.request
    refs = []

    def hooked(self, *a, **kw):
        t = Thing()
        if kind == "weakref":
            refs[:] = [weakref.ref(t, fire)]
        del t
        return request(self, *a, **kw)
    http.client.HTTPConnection.request = hooked

sys.argv = sys.argv[4:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
runpy.run_path(sys.argv[0], run_name="__main__")
