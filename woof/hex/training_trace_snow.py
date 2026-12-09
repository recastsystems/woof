"""Keep a new trace of snow from becoming a fall-speed donor in training replay."""


def kernel(source):
    """Apply after the ice decision transform and any optional cloud-radius transform."""
    ctx = "unsigned char* decisions; int replay;"
    assign = "ctx.decisions = decisions + ((long long)sub*columns+c)*nz; ctx.replay = replay;"
    ballot = "TEMPO_BALLOT_ROWS(rows, rs[k] > PS(r1))"
    fallback = "if (!(rs[k] > PS(r1))) vt[k] = vt[tempo_next_active(rows, k, nz)];"
    anchors = (ctx, assign, ballot, fallback)
    if any(source.count(marker) != 1 for marker in anchors):
        raise ValueError("unexpected TEMPO snow donor or context layout")
    source = source.replace(ctx, ctx + " unsigned char* snow_donors;")
    source = source.replace(assign, assign + " ctx.snow_donors = decisions + ((long long)(steps+sub)*columns+c)*nz;")
    # Keep snow mass live. The bitmap controls the fall-speed donor and therefore
    # its downward fill and the Courant-based sedimentation substep calculation.
    source = source.replace(ballot, "TEMPO_BALLOT_ROWS(rows, training_snow_donor(C.snow_donors[k-1], C.replay, rs[k], PS(r1)))")
    source = source.replace(fallback,
        "if (!(rows[(k-1)/32] & (1u << ((k-1)%32)))) vt[k] = vt[tempo_next_active(rows, k, nz)];")
    function = """
__device__ __forceinline__ bool training_snow_donor(unsigned char& word, int replay, float mass, float cutoff) {
    const bool live = mass > cutoff;
    const bool was_visited = (word & 3) != 0;
    const bool was_donor = training_decide(word, replay, live);
    const bool suppress = replay && was_visited && !was_donor && live && mass <= 1.e-9f;
    if (suppress) word |= 16;
    return live && !suppress;
}
"""
    end = source.index("return selected;") + len("return selected;")
    at = source.index("}", end) + 1
    return source[:at] + function + source[at:]
