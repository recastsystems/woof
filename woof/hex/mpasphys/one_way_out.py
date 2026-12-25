"""Searches that leave their loop one way only, so the columns of a group of 32 stay together.

A column scheme's search (the decade of a mixing ratio, the melting level) leaves its loop from inside a condition, as the
Fortran does. On sm_75 to sm_90 the compiler lets the columns that leave at different turns run on as separate groups, and
an address or a level counter it keeps once for the whole group is then moved once by each of them.

THE BREAKAGE THIS PREVENTS (0.7.13, one call of the land-ice columns over the Alps: 65 values off by up to 0.0099 K; woof
3.0.20: a start over the Alps stopped with an illegal address). Which columns part depends on timing, so no rerun clears a
kernel: ``tools/build_kernel_packs.py`` reads the machine code of every packed kernel for it.

:func:`flagged` ends a loop that jumps to the label behind it by a flag in its own test. The jump is the last statement of
the loop's body, and the step to the next turn is left out once the flag is set: the counter, which Thompson's aerosol
table search reads after its loop, and every other value are the ones the jump gave.
"""
from __future__ import annotations

import re

#: A jump out of a loop to the label right behind it: only closing braces and comments stand between them.
_JUMP = re.compile(r"goto (?P<label>\w+);(?P<between>(?:[\s}]|//[^\n]*\n)*)\b(?P=label):[ \t]*;")
_FOR = re.compile(r"\bfor ?\((?P<first>[^;\n]*);(?P<test>[^;\n]*);(?P<step>[^{;\n]*)\) ?\{")


def _open(text: str) -> int:
    """How many blocks stand open at the end of ``text``, which starts at a block's brace; 0 when that block has closed."""
    depth = 0
    for brace in re.findall(r"[{}]", re.sub(r"//[^\n]*", "", text)):
        depth += 1 if brace == "{" else -1
        if depth == 0:
            return 0
    return depth


def flagged(text: str) -> str:
    """``text`` with every search that jumps to the label right behind its loop ended by a flag instead."""
    out, last = [], 0
    for jump in _JUMP.finditer(text):
        label, head = jump.group("label"), None
        closed = re.sub(r"//[^\n]*", "", jump.group("between")).count("}")
        for found in _FOR.finditer(text, last, jump.start()):
            standing = _open(text[found.end() - 1:jump.start()])
            if standing:                        # the innermost loop the jump stands in is the one it has to end
                head = found if standing == closed else None
        if head is None or re.search(r"\b(?:while|do|switch)\b", text[head.end():jump.start()]) \
                or len(re.findall(rf"\bgoto {label};", text[last:jump.end()])) != 1:
            continue                            # a jump out of something else than one loop, or one of several
        flag = f"at_{label}"
        out += [text[last:head.start()], f"bool {flag}=false;\nfor({head['first']};({head['test'].strip()})&&!{flag};"
                f"(void)({flag}||(({head['step'].strip()}),true))) {{",
                text[head.end():jump.start()], f"{flag}=true;", jump.group("between")]
        last = jump.end()
    return "".join(out) + text[last:] if out else text


#: NSSL's gather of the next chunk of cloudy cells: full, it jumps out of the loops over the levels and the columns, past
#: the reset of the column it goes on from.
_GATHER = re.compile(r"\{ goto (?P<label>nssl_label_\d+); \}(?P<ends>(?:[\s}]|//[^\n]*\n)*)nxmpb = 1;(?P<end>(?:[\s}]|//[^\n]*\n)*)"
                     r"\b(?P=label): ;")


def gathers(text: str) -> str:
    """NSSL's ``text`` with a full chunk ending both gather loops by a flag; the indices stay on the chunk's last cell."""
    out, last = [], 0
    for jump in _GATHER.finditer(text):
        flag = f"at_{jump.group('label')}"
        heads = [m for m in _FOR.finditer(text, last, jump.start()) if _open(text[m.end() - 1:jump.start()])][-2:]
        ends = [re.sub(r"//[^\n]*", "", jump.group(name)).count("}") for name in ("ends", "end")]
        if len(heads) != 2 or [_open(text[m.end() - 1:jump.start()]) for m in heads] != [ends[0] + 1, ends[0]] or ends[1] != 1:
            raise ValueError(f"one_way_out: {jump.group('label')} does not leave two nested loops")
        out += [text[last:heads[0].start()], f"bool {flag}=false;\n"]
        for head, end in zip(heads, (heads[1].start(), jump.start())):
            out += [f"for ({head['first']}; ({head['test'].strip()}) && !{flag}; (void)({flag}||(({head['step'].strip()}),true))) {{",
                    text[head.end():end]]
        out += [f"{{ {flag} = true; }}", jump.group("ends"), f"if (!{flag}) nxmpb = 1;", jump.group("end")]
        last = jump.end()
    return "".join(out) + text[last:]


#: a loop of the MPAS translator: its own labels at the start and the end of its body and right behind it.
_LABELLED = re.compile(r"\bfor \((?P<first>[^;{}]*);(?P<test>[^;{}]*);(?P<step>[^{}]*?)\) \{ (?P<name>\w+)_cycle: ;")


def labelled(text: str) -> str:
    """``text`` with every labelled loop that jumps to its ``_exit`` or returns ended by a flag; a jump goes to ``_continue``.

    A return becomes the jump and a return right behind the loop. One from inside two loops is not rewritten: it raises.
    """
    at = 0
    while head := _LABELLED.search(text, at):
        name, at = head.group("name"), head.end()
        end = f"}} {name}_exit: ;"
        stop = text.index(end, at)
        body, leaves = text[at:stop], False
        inner = [(m.start(), body.index(f"}} {m.group('name')}_exit: ;", m.end())) for m in _LABELLED.finditer(body)]
        own = [m for m in re.finditer(rf"\bgoto {name}_exit;|\breturn;", body) if not any(a < m.start() < b for a, b in inner)]
        if len(own) != len(re.findall(rf"\bgoto {name}_exit;|\breturn;", body)):
            raise ValueError(f"one_way_out: a jump leaves {name} and a loop inside it at once")
        if not own:
            continue
        for jump in reversed(own):
            gone = jump.group() == "return;"
            leaves |= gone
            body = (body[:jump.start()] + f"{{ {name}_out = true; {f'{name}_gone = true; ' if gone else ''}goto {name}_continue; }}"
                    + body[jump.end():])
        test, step = head.group("test").strip(), head.group("step").strip()
        flags = f"bool {name}_out; {name}_out = false; " + (f"bool {name}_gone; {name}_gone = false; " if leaves else "")
        start = (f"{flags}for ({head.group('first').strip()}; {f'({test}) && ' if test else ''}!{name}_out; "
                 + (f"(void)({name}_out||(({step}),true))" if step else "") + f") {{ {name}_cycle: ;")
        text = text[:head.start()] + start + body + end + (f" if ({name}_gone) return;" if leaves else "") + text[stop + len(end):]
        at = head.start() + len(start)
    return text

#: A Fortran loop made of two labels: entered at its second one, taken again from either.
_ENTERED = re.compile(r"goto (?P<test>__label_\w+);\s*(?!(?P=test)\b)(?P<raise>__label_\w+):;")
_WAYS = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|(?P<open>\{)|(?P<close>\})|(?P<loop>\bwhile \(1\)\s*(?=\{))"
                   r"|\bgoto (?P<to>\w+);|(?P<leave>\breturn(?: \w+)?;)|(?P<other>\breturn\b)|(?P<label>\b\w+):;", re.S)


def _entered(text: str) -> str:
    """``text`` with a loop entered in its middle (GF-Li's search for the cloud base) as ``while (1)`` with a first part."""
    while head := _ENTERED.search(text):
        test, up = head.group("test"), head.group("raise")
        name = up.removeprefix("__label_")
        middle = re.compile(rf"\b{test}:;").search(text, head.end())
        jumps = [m for m in re.finditer(rf"\bgoto (?:{test}|{up});", text[middle.end():])]
        done = re.compile(r"\n[^\n]*\b(__label_\w+):;").search(text, middle.end())
        inside = [m for m in jumps if middle.end() + m.start() < done.start()]
        body = text[middle.end():done.start()]
        for jump in reversed(inside):
            again = "true" if jump.group() == f"goto {up};" else "false"
            body = body[:jump.start()] + f"{{ up_{name} = {again}; goto turn_{name}; }}" + body[jump.end():]
        text = (text[:head.start()] + f"bool up_{name}; up_{name} = false;\nwhile (1) {{ if (up_{name}) {{" + text[head.end():middle.start()]
                + "}" + body + f"\ngoto {done.group(1)};\nturn_{name}:; }}" + text[done.start():])
    return text


def ways(text: str) -> str:
    """``text``, a scheme the Fortran compiler wrote out in C, with every ``while (1)`` left one way only.

    A loop that is left from several places notes which one, ends its turn and ends by its own test; the jump stands behind
    the loop. A loop with a single way out is not touched. A ``return`` of the function's result is one of the ways.
    """
    text = _entered(text)
    blocks, loops, jumps, labels, function, pending = [], [], [], {}, 0, None
    for token in _WAYS.finditer(text):
        if token.group("open"):
            if not blocks:
                function += 1
            blocks.append(pending)
            pending = None
        elif token.group("close"):
            loop = blocks.pop()
            if loop is not None:
                loops[loop]["end"] = token.start()
        elif token.group("loop"):
            pending = len(loops)
            loops.append({"start": token.start(), "head": token.end(), "ways": []})
        elif token.group("to") or token.group("leave"):
            jumps.append((token, function, [b for b in blocks if b is not None]))
        elif token.group("other"):
            if any(b is not None for b in blocks):
                raise ValueError("one_way_out: a translated loop returns an expression")
        elif token.group("label"):
            labels[function, token.group("label")] = [b for b in blocks if b is not None]
    left = [(token, [b for b in inside if not token.group("to") or b not in labels[place, token.group("to")]]) for token, place, inside in jumps]
    for token, out in left:
        for loop in out:
            loops[loop]["ways"].append(token.group())
    edits, behind_loop = [], set()
    for token, out in left:
        behind = token.group()
        for loop in out:                                                # from the outermost loop inwards
            if len(loops[loop]["ways"]) > 1:
                way = sorted(set(loops[loop]["ways"])).index(token.group()) + 1
                if (loop, way) not in behind_loop:
                    behind_loop.add((loop, way))
                    edits.append((loops[loop]["end"] + 1, way, 0, f"\nif (way_{loop} == {way}) {behind}"))
                behind = f"{{ way_{loop} = {way}; goto turn_{loop}; }}"
        if behind[0] == "{":
            edits.append((token.start(), 0, len(token.group()), behind))
    for number, loop in enumerate(loops):
        if len(loop["ways"]) > 1:
            edits += [(loop["start"], 0, loop["head"] - loop["start"], f"int way_{number}; way_{number} = 0;\nwhile (way_{number} == 0) "),
                      (loop["end"], 0, 0, f"turn_{number}:; ")]
    out, last = [], 0
    for at, _, taken, new in sorted(edits, key=lambda e: e[:2]):
        out += [text[last:at], new]
        last = at + taken
    return "".join(out) + text[last:]
