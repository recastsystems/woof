# Legacy Level-II test volume

`KTLX19990503_233134.gz` is the first 736 records of the archived volume
`1999/05/03/KTLX/KTLX19990503_233134.gz` on the `unidata-nexrad-level2` bucket
(NOAA NEXRAD Level-II, US government data), re-gzipped: the 24-byte `ARCHIVE2.026`
header, the 0.5-degree surveillance cut and its Doppler partner (734 Message-1
radials), and the two RDA status messages (Message 2) among them.

- archived file: 2,302,666 bytes, sha256 32b6c6aee96bb3f5b9a0c895c097afff69d4ae617570e35ce06bb5f70325e96f
- this expansion: 1,789,976 bytes, sha256 488e234ddb9b70270e19ce5c1f92b442e927bf2d0d8450d8cc1439c2ad62dc90

The name is the archive key on purpose: a legacy header names no site, and the
decoder takes the site from the key. `tests/legacy_message_1.rs` reads it.
