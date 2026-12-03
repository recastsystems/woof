"""One optional observer of kernel launches. Empty by default.

The kernel loaders (``woof.core.kernels`` and ``woof.core.ieee_module``)
pass every function handle they hand out through :func:`observed`.  With the
slot empty (``OBSERVER is None``, the default and every forecast's state) that
returns the handle itself: the same object, the same launch, nothing added.

With an observer attached (``woof.ad.observer.attach``), handles fetched from
then on are wrapped so the observer is told about each launch before and after
it runs, with the launch's own arguments.  The observer reads; it must not
write to the arrays it is shown.  Handles fetched before the observer was
attached are not seen.  Modules the loaders hand out (:func:`observed_module`),
the regional suite's own inline modules, and the elementwise kernels built
through :func:`observed_elementwise` are seen the same way.

This replaces patching CuPy or package attributes at run time: the adjoint
machinery attaches here and nowhere else.  No CuPy import, so the CPU tests
and source inventories can read it.
"""
from __future__ import annotations

#: The attached observer, or None.  Called as ``observer(phase, kernel, args,
#: kwargs)`` with ``phase`` "before" or "after" and ``kernel`` the
#: :class:`ObservedKernel` (``module_key`` and ``name`` say which kernel).
OBSERVER = None


class ObservedKernel:
    """A kernel handle that tells the observer about each launch."""

    __slots__ = ("function", "module_key", "name")

    def __init__(self, function, module_key: str, name: str):
        self.function = function
        self.module_key = module_key
        self.name = name

    def __call__(self, *args, **kwargs):
        observer = OBSERVER
        if observer is None:
            return self.function(*args, **kwargs)
        observer("before", self, args, kwargs)
        result = self.function(*args, **kwargs)
        observer("after", self, args, kwargs)
        return result

    def __getattr__(self, attribute):
        return getattr(self.function, attribute)


def observed(function, module_key: str, name: str):
    """``function`` itself while the slot is empty; a watched handle otherwise."""
    if OBSERVER is None or isinstance(function, ObservedKernel):
        return function
    return ObservedKernel(function, module_key, name)


class ObservedModule:
    """A compiled module whose function handles are watched (see :func:`observed`)."""

    __slots__ = ("module", "module_key")

    def __init__(self, module, module_key: str):
        self.module = module
        self.module_key = module_key

    def get_function(self, name, *args, **kwargs):
        return observed(self.module.get_function(name, *args, **kwargs), self.module_key, name)

    def __getattr__(self, attribute):
        return getattr(self.module, attribute)


def observed_module(module, module_key: str):
    """``module`` itself while the slot is empty; a module of watched handles otherwise."""
    if OBSERVER is None or isinstance(module, ObservedModule):
        return module
    return ObservedModule(module, module_key)


class ObservedElementwise(ObservedKernel):
    """An elementwise kernel that tells the observer about each launch.

    ``nin`` and ``nout`` are the kernel's own input and output counts: the
    observer needs them to know which call arguments are outputs.
    """

    __slots__ = ("nin", "nout")

    def __init__(self, function, name: str, nin: int, nout: int):
        super().__init__(function, "elementwise", name)
        self.nin = int(nin)
        self.nout = int(nout)


def observed_elementwise(kernel):
    """An elementwise kernel, watched at each launch while an observer is attached.

    Unlike handles, an elementwise kernel is built once and kept by the module
    that built it, so the wrapper is always made: with the slot empty its call
    is the kernel's own call and nothing else.
    """
    if isinstance(kernel, (ObservedElementwise, _ElementwiseSlot)):
        return kernel
    return _ElementwiseSlot(kernel)


class _ElementwiseSlot:
    """Calls the kernel directly while the slot is empty; reports launches otherwise."""

    __slots__ = ("kernel",)

    def __init__(self, kernel):
        self.kernel = kernel

    def __call__(self, *args, **kwargs):
        observer = OBSERVER
        if observer is None:
            return self.kernel(*args, **kwargs)
        k = self.kernel
        watched = ObservedElementwise(k, k.name, k.nin, k.nout)
        observer("before", watched, args, kwargs)
        result = k(*args, **kwargs)
        observer("after", watched, args, kwargs)
        return result

    def __getattr__(self, attribute):
        return getattr(self.kernel, attribute)
