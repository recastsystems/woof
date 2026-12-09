# WOOF-RDA: rapid data assimilation (experimental, opt-in)

WOOF-RDA brings Level II weather radar and surface station reports into a WOOF-HEX-A forecast by 4D-Var,
then runs the forecast and draws its maps. It is experimental and off by default: it is a separate
distribution, `recast-woof-rda`, and `recast-woof` without it has no rda door; its help and every
other door are the same with or without it.

```bash
python -m pip install 'recast-woof[rda,gpu]'
woof-rda --help
woof-rda doctor --engine fast --gpu 0
```

Once it is installed the same program is also reached as woof rda (for example woof rda --help); this page
writes `woof-rda`, the command that exists on every install of the distribution.

Its page, with a whole cycle from a regional mesh to maps, its engines, the cards they need and their
limits, is `recast-woof-rda/README.md` in this repository (the PyPI page of recast-woof-rda).

- It runs on WOOF-HEX-A as installed (`woof.hex`) and draws with WOOF's Rust renderer; nothing of
  gpuwm-hex is installed beside it.
- The contiguous United States only; the `fast` engine takes one 32 GB card, the `4dvar` engine one
  96 GB card.
- No forecast skill is claimed for this release.
