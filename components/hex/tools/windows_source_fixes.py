#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The few lines of a pinned engine source that build only on Unix, written for both, in the Windows build's copy.

    python tools/windows_source_fixes.py ENGINE_TREE

tools/build_windows_programs.sh calls it on a hard-linked copy of each pinned revision, so a fixed file is written as a
new file and the revision itself stays as pinned.  Each fix keeps the Unix lines under ``#[cfg(unix)]``: the Linux
programs built from the copy are the pinned ones.  A fix whose lines a revision does not have (an older one without the
file, or a later one that has the fix) is skipped and named."""
from __future__ import annotations

import sys
from pathlib import Path

#: path in the engine tree -> [(the Unix-only lines, the lines for both)]
FIXES: dict[str, list[tuple[str, str]]] = {
    # The store's mesh reader reads a range with pread.  Windows' positioned read is seek_read, which may return less.
    "tools/rustwx/crates/rw-store-mesh/src/read.rs": [(
        """        use std::os::unix::fs::FileExt;
        let end = (r.offset + r.len).min(self.len);
        if r.offset >= end {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u8; (end - r.offset) as usize];
        self.file.read_exact_at(&mut buf, r.offset).map_err(|e| crate::Error(e.to_string()))?;
        Ok(buf)""",
        """        let end = (r.offset + r.len).min(self.len);
        if r.offset >= end {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u8; (end - r.offset) as usize];
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(&self.file, &mut buf, r.offset)
            .map_err(|e| crate::Error(e.to_string()))?;
        #[cfg(windows)]
        {
            let mut done = 0usize;
            while done < buf.len() {
                let n = std::os::windows::fs::FileExt::seek_read(&self.file, &mut buf[done..], r.offset + done as u64)
                    .map_err(|e| crate::Error(e.to_string()))?;
                if n == 0 {
                    return Err(crate::Error("the file ended inside a range".to_string()));
                }
                done += n;
            }
        }
        Ok(buf)""")],
}


def apply(tree: Path) -> list[str]:
    done = []
    for name, pairs in FIXES.items():
        path = tree / name
        if not path.is_file():
            print(f"windows fix skipped, no {name}", file=sys.stderr)
            continue
        text = original = path.read_text(encoding="utf-8")
        for old, new in pairs:
            if text.count(old) != 1:
                print(f"windows fix skipped in {name}: its lines are not there once", file=sys.stderr)
                continue
            text = text.replace(old, new)
        if text != original:
            path.unlink()                           # a hard link of the pinned tree: write a file of its own
            path.write_text(text, encoding="utf-8", newline="\n")
            done.append(name)
            print(f"windows fix applied: {name}", file=sys.stderr)
    return done


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
