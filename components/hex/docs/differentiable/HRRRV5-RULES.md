# Experimental: the hrrrv5 window rules (`--hrrrv5-rules experimental`)

> **`adjoint-test` runs it on every hrrrv5 row; the gradient doors say when a row has no pass.** The one whole 3 km
> window run with the switch (0.7.0) failed the dot test's drift bar, all 8 of 8 directions on one side (mean +0.06
> roundings, 6 standard errors), on the row's float32 cloud tangent (`tlfd-fp32.cubin`). The full-physics rows
> leaned the same way on that tangent and passed on the double one. So the switch now runs every window on the
> double cloud tangent (`latest/img/ti2.tlf.cubin`, the 120 km rows' own; on a 9.0 card its 9.0 image; where a
> `--cloud-derivative` rule of the 3 km storm box runs, that rule's own double tangent, its `tlfd64` image), and
> `adjoint-test --hrrrv5-rules experimental` runs on every hrrrv5 row: its output is the verdict. `tangent`,
> `sensitivity`, `param-grad` and `SensitivitySession` print one line on a row whose table entry
> (`hrrrv5_rules.passed`) names no passing `adjoint-test` with it, naming the command that gives it, and refuse by
> name a row whose entry names a failing one (`hrrrv5_rules.failed`).

Off by default. Opt-in and experimental: without the switch every recording and every window is the one of the
release before these rules, word for word.

## What the switch does

> **In WOOF 1.2.10** recording a plan from a user-supplied start (`--init FILE`, `--init example`) is not supported: the derivative commands run on the example rows' own plans (`--row`).

`--hrrrv5-rules experimental` on `woof hex tangent`, `adjoint-test`, `sensitivity` and `param-grad` sets one
environment word, `AD_HRRRV5_RULES=1`, for the recorder's coverage and the window runner. It gives them these rules:

| Kernel kind | Rule | What reaches it |
|---|---|---|
| `add_pair_inplace_f32` (`target += first + second`) | exact linear rule, `R::AddPair` | a recording from `--init` with the switch on: it runs the `hrrrv5-rules` route (the derivative forms with the forecast's fused pair add and two-month ozone; `--record-route hrrrv5-rules`, refused without the switch); the published rows record the plain pair add |
| `ozone_time_pair` (two-month ozone interpolation) | exact linear rule, `win_ozone_time_pair_tl/_ad` | the same; the published rows record the twelve-month form (`ozone_time`) |
| `mynn_pre_rp1`, `mynn_post_rp1` (MYNN's correct-mode moisture conversions) | exact rules with the launch's own inputs taped, `win_mynn_pre_rp1_*`, `win_mynn_post_rp1_*` | not reachable from any door, by name: these are the MPAS v8.4.2 suite MYNN's (`bl_mynn`, finding RP1) conversions, and every adjoint row is hrrrv5, whose RRFS MYNN-EDMF launches neither kernel in either mode. hrrrv5's correct mode runs the RRFS fork corrections instead (MY1-MY5 on MYNN-EDMF v6.1.1, SF1 on MYNN-SFC v6.1.0, TP1-TP6 on TEMPO v3.2.5), none of which has a derivative image, so `--physics-mode correct` stays refused with the switch on, and its refusal says this |
| `hex_hail_mask`, `hex_hail_duration`, `hex_hail_gather`, `hex_hail_psd_fold`, `hailcast_columns_wrf39`, `hail_psd` | identity both ways (they write hail diagnostics only) | the 3 km rows' hail diagnostics; `hailcast_columns` (WRF 4.6.1) has no rule and is refused by name |

From Python, pass the same words to the session:

```python
from woof.hex.ad_session import SensitivitySession

with SensitivitySession("runs/opt", row="hrrrv5-q3.96.38278.n40.60w91.30", steps=15,
                        words=["--hrrrv5-rules", "experimental"]) as s:
    g = s.gradient("theta_m", circle="40.6,-91.3,150", levels="1-10")
```

A plan sealed with the switch on is refused, before any card is taken, by a door run without it ("pass
--hrrrv5-rules experimental"); a runner older than these rules is refused by name for such a plan.

## How the rules were checked

Each window kernel was run on the arguments the released 0.6.2 forecast passed to the forward kernel it
differentiates (60 km global mesh x1.163842, GFS 2026-11-25 00Z): the tangent against the forward (the released
kernel applied to the direction for the linear ones, a Taylor test of slope 2 against the double-precision formula
for the RP1 conversions), the transpose over the whole launch with both sides non-zero and every overwritten output's
cotangent cleared, a repeat and a zero direction. All held to single-precision rounding. These are kernel tests: the
published rows' whole windows never launch these kinds, so a whole window with them live has not been through the
release's check. That is what "experimental" means here.

## In the source tree, built into nothing

(The Grell-Freitas cumulus derivative left this list in 0.7.4: it is built into the kernel set
`storm-bs5-lean2-astra2-dyn6-gf` and reached by `--cumulus cu_grell_freitas`, experimental; COVERAGE-BY-SUITE.md.)

- **MYNN-EDMF v6.1.1 and the MYNN surface layer v6.1.0** as generator inputs (`mynn/build_v611.sh`,
  `p4/build.sh` with `MYNNSFC_V610_SRC`): the doors differentiate exact mode, MYNN-EDMF c6d08709 and the surface
  layer v6.0.0 (LIMITS.md).
## What the rules freeze

Nothing: the paired add, the ozone interpolation and the RP1 conversions are differentiated exactly (the ozone weights
depend on the date only). The HAILCAST fields carry no gradient.
