//! The bucket counters of a netCDF-4 history as WRF writes it: compressed integers.
use rustwx_calc::buckets::refill_from;
use wrf_core::WrfFile;

/// The breakage this prevents: the header of a compressed integer field can hold a null message of no length before
/// its layout message (ISLTYP and IVGTYP have one in WRF's own files). The reader took it for the end of the header, so
/// I_RAINNC could not be read, and a WRF run with buckets got no rain map and no points table.
#[test]
fn a_compressed_counter_behind_a_null_message_is_read() {
    // RAINNC is 0.25 x the cell's number, I_RAINNC the cell's number modulo 7, BUCKET_MM 5.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/buckets_null_message.nc");
    let file = WrfFile::open(path).unwrap();
    let mut rain = file.read_var("RAINNC", 0).unwrap();
    assert_eq!(rain.len(), 20);
    refill_from(&file, "RAINNC", 0, &mut rain).unwrap();
    for (cell, value) in rain.iter().enumerate() {
        assert_eq!(*value, 0.25 * cell as f64 + 5.0 * (cell % 7) as f64, "cell {cell}");
    }
}
