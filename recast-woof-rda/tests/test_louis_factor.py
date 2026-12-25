"""The ground exchange of the 4D-Var's inner model over warm ground is Louis's (1979), with b = 9.4 below the line too.

Breakage prevented: up to 1.2.11 that factor was missing. A 2 m/s wind over ground 5 K warmer than the air was held by 90 mm/s
instead of 44, and the search blamed the reports of wind and temperature for it. Runs without a card, on the kernel's text."""
import re

from woof_rda.engines.fourdvar import pbl_sfclay_lsm_rad_ad as P


def test_both_directions_carry_the_factor_below_the_line():
    text = P._PBL_CUDA_SRC
    value = lambda name: eval(re.search(rf"#define {name} \(([^)]*)\)", text).group(1).replace("f", ""))
    assert abs(value("LOUIS_CM") - 9.4 * 7.4) < 1e-6 and abs(value("LOUIS_CH") - 9.4 * 5.3) < 1e-6
    body = re.sub(r"#define[^\n]*|//[^\n]*", "", text)
    assert body.count("LOUIS_CM") == body.count("LOUIS_CH") == 3               # forward once, reverse twice
    assert not re.search(r"\b(7\.4|5\.3)f\s*\*\s*s\.c[dh]n", body)
