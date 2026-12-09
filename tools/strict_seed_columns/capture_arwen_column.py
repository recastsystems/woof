"""hook_run.py OUTNPZPREFIX J I STEPS -- woof run ARGS...: diagnosis only. Runs `woof run` in this process with
woof.core.thompson_classic.apply_classic wrapped: on the listed call numbers (one call per model step) the column
(J, I) of the state and the adapter scratch is saved before and after the call. Nothing is changed."""
def _main():
    import sys, numpy as np
    prefix, J, I, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), {int(s) for s in sys.argv[4].split(",")}
    assert sys.argv[5] == "--"
    rest = sys.argv[6:]
    import woof.core.thompson_classic as tc
    orig = tc.apply_classic
    count = [0]
    FIELDS = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "p", "thp", "thb", "php", "phb", "w")
    SCR = ("mp_th", "mp_pii", "mp_thompson_temperature", "mp_dz8w", "mp_thompson_saved_theta",
           "mp_thompson_graupel_number_shadow")
    def col(a):
        a = a.get() if hasattr(a, "get") else np.asarray(a)
        return np.ascontiguousarray(a[..., J, I]) if a.ndim >= 2 else a
    def wrapped(state, cfg, dt, table_owner, **kw):
        count[0] += 1
        n = count[0]
        if n not in steps:
            return orig(state, cfg, dt, table_owner, **kw)
        rec = {"dt": np.float32(dt)}
        for f in FIELDS:
            v = getattr(state, f, None)
            if v is not None:
                rec["in_" + f] = col(v)
        out = orig(state, cfg, dt, table_owner, **kw)
        for f in FIELDS[:8]:
            rec["out_" + f] = col(getattr(state, f))
        for s in SCR:
            a = state.existing_scratch(s)
            if a is not None:
                rec["scr_" + s] = col(a)
        names = ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr")
        for nm, a in zip(names, out):
            rec["out_" + nm] = col(a)
        np.savez(f"{prefix}_{n:04d}.npz", **rec)
        print(f"hook: saved call {n}", flush=True)
        return out
    tc.apply_classic = wrapped
    sys.argv = ["woof", "run"] + rest
    from woof.__main__ import main
    sys.exit(main())


if __name__ == "__main__":
    _main()
