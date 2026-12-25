//! CPU replay of the resident diagnostic product kernels.
//!
//! Inputs are already diagnosed float32 planes, including compound events.
//! Member order and every arithmetic operation follow `batch_products._SOURCE`.
//! No headline diagnostic, forecast state, or forecast CUDA stream is used here.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use netcrust::{DataType, File};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const REQUEST_SCHEMA: &str = "gpuwm-ensemble-diagnostic-reduce.request.v1";
pub const ABI: &str =
    "gpuwm-ensemble-diagnostic-reduce.v1\tf32-words\tf64-two-pass\tmember-order\tsha256\tmember-weights-v1";
const RESPONSE_SCHEMA: &str = "gpuwm-ensemble-diagnostic-reduce.v1";
const PACK_CONTRACT: &str = "gpuwm-ensemble-diagnostic-spool.v1";
const MISSING: f32 = f32::from_bits(0x7fc00000);

/// CuPy compiles the diagnostic kernels with `--ftz=true`. PTX flushes
/// subnormal f32 comparison operands and f32 endpoints of float conversions
/// to signed zero. Stored words remain unchanged until a numeric operation.
fn cuda_float(value: f32) -> f32 {
    let bits = value.to_bits();
    if bits & 0x7f800000 == 0 {
        f32::from_bits(bits & 0x80000000)
    } else {
        value
    }
}

fn cuda_promote(value: f32) -> f64 {
    f64::from(cuda_float(value))
}

fn cuda_demote(value: f64) -> f32 {
    cuda_float(value as f32)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    member_order: Vec<u64>,
    #[serde(default)]
    member_weights: Option<Vec<f64>>,
    shape: [usize; 2],
    valid_time: String,
    packs: Vec<PackRequest>,
    fields: Vec<FieldRequest>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PackRequest {
    path: PathBuf,
    member_ids: Vec<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldRequest {
    field: String,
    threshold_bits: Vec<u32>,
    comparison: Comparison,
    paintball: bool,
    spaghetti: bool,
    postage_stamp: bool,
    /// Percentile levels (0 to 100, float32 words), experimental and opt-in. Absent from every default request, so
    /// a default request's bytes and its buffers are unchanged; a binary that has it says so with the `percentile`
    /// token of `--ensemble-products-abi` (the reducer's own ABI line is unchanged, so an older Python accepts it).
    #[serde(default)]
    percentile_bits: Vec<u32>,
    /// Radii of the neighbourhood chances (NMEP) in cells of this grid, float64 words. A binary that makes them says so
    /// with the `nmep-cpu` token of `--ensemble-products-abi`.
    #[serde(default)]
    nmep_cell_bits: Vec<u64>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Comparison {
    Ge,
    Gt,
    Le,
    Lt,
}

impl Comparison {
    fn selected(self, value: f32, threshold: f32) -> bool {
        let value = cuda_float(value);
        let threshold = cuda_float(threshold);
        match self {
            Self::Ge => value >= threshold,
            Self::Gt => value > threshold,
            Self::Le => value <= threshold,
            Self::Lt => value < threshold,
        }
    }
}

struct Pack {
    file: File,
    /// Local pack slot to its position in the complete ordered roster.
    positions: Vec<usize>,
}

#[derive(Debug, Serialize)]
struct BufferReceipt {
    name: String,
    path: PathBuf,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: usize,
    sha256: String,
}

#[derive(Debug, Serialize)]
struct Receipt {
    schema: &'static str,
    members: usize,
    shape: [usize; 2],
    buffers: Vec<BufferReceipt>,
    member_weights: Vec<f64>,
    normalized_member_weights: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct Statistics {
    mean: f32,
    spread: f32,
    minimum: f32,
    maximum: f32,
    finite_count: u32,
}

fn checked_elements(shape: &[usize]) -> Result<usize, String> {
    shape.iter().try_fold(1usize, |elements, &extent| {
        if extent == 0 {
            return Err("diagnostic buffer extents must be positive".into());
        }
        elements
            .checked_mul(extent)
            .ok_or_else(|| "diagnostic buffer shape overflows addressable memory".into())
    })
}

fn safe_field(field: &str) -> bool {
    let mut bytes = field.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn validate_request(request: &Request) -> Result<(), String> {
    if request.schema != REQUEST_SCHEMA {
        return Err(format!("diagnostic reducer requires {REQUEST_SCHEMA}"));
    }
    if request.member_order.is_empty()
        || request.member_order.len() > i32::MAX as usize
        || request.member_order.iter().collect::<HashSet<_>>().len() != request.member_order.len()
    {
        return Err(
            "member_order must be a nonempty unique roster within the kernel member range".into(),
        );
    }
    if let Some(weights) = &request.member_weights {
        if weights.len() != request.member_order.len() || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
            || !weights.iter().any(|w| *w > 0.0) {
            return Err("member_weights needs one finite mass per member, none negative and not all zero".into());
        }
    }
    checked_elements(&[
        request.member_order.len(),
        request.shape[0],
        request.shape[1],
    ])?
    .checked_mul(4)
    .ok_or("diagnostic float32 input size overflows addressable memory")?;
    if request.valid_time.is_empty() || request.packs.is_empty() || request.fields.is_empty() {
        return Err("valid_time, packs and fields must be nonempty".into());
    }
    let mut names = HashSet::new();
    for field in &request.fields {
        if !safe_field(&field.field) || !names.insert(&field.field) {
            return Err("diagnostic fields must be unique safe NetCDF identifiers".into());
        }
        let thresholds: Vec<_> = field
            .threshold_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        for (index, &threshold) in thresholds.iter().enumerate() {
            if !threshold.is_finite() || thresholds[..index].contains(&threshold) {
                return Err(format!(
                    "{} thresholds must be unique finite float32 values",
                    field.field
                ));
            }
        }
        let levels: Vec<_> = field.percentile_bits.iter().copied().map(f32::from_bits).collect();
        for (index, &level) in levels.iter().enumerate() {
            if !level.is_finite() || !(0.0..=100.0).contains(&level) || levels[..index].contains(&level) {
                return Err(format!(
                    "{} percentile levels must be unique finite float32 values from 0 to 100",
                    field.field
                ));
            }
        }
        let radii: Vec<_> = field.nmep_cell_bits.iter().copied().map(f64::from_bits).collect();
        for (index, &radius) in radii.iter().enumerate() {
            if !radius.is_finite() || radius <= 0.0 || radii[..index].contains(&radius) {
                return Err(format!("{} neighbourhood radii must be unique positive finite cells", field.field));
            }
        }
        if !radii.is_empty() && thresholds.is_empty() {
            return Err(format!("{} neighbourhood chances need thresholds", field.field));
        }
        if (field.paintball || field.spaghetti) && thresholds.is_empty() {
            return Err(format!("{} contour products need thresholds", field.field));
        }
        if field.spaghetti && request.shape.iter().any(|&extent| extent < 2) {
            return Err(format!(
                "{} spaghetti needs two points per side",
                field.field
            ));
        }
        let cells = checked_elements(&request.shape)?;
        let members = request.member_order.len();
        if !thresholds.is_empty() {
            checked_elements(&[thresholds.len(), cells])?
                .checked_mul(4)
                .ok_or("diagnostic probability size overflows addressable memory")?;
        }
        if field.paintball {
            checked_elements(&[thresholds.len(), members.div_ceil(64), cells])?
                .checked_mul(8)
                .ok_or("diagnostic paintball size overflows addressable memory")?;
        }
        if field.spaghetti {
            checked_elements(&[
                thresholds.len(),
                members,
                request.shape[0] - 1,
                request.shape[1] - 1,
            ])?;
        }
    }
    Ok(())
}

fn string_attribute(file: &File, name: &str) -> Result<String, String> {
    file.attribute(name)
        .and_then(|attribute| attribute.as_string().map(str::to_owned))
        .ok_or_else(|| format!("diagnostic pack is missing string attribute {name}"))
}

fn typed_shape(
    file: &File,
    name: &str,
    dtype: DataType,
    dimensions: &[&str],
    shape: &[usize],
) -> Result<(), String> {
    let variable = file
        .variable(name)
        .ok_or_else(|| format!("missing diagnostic variable {name}"))?;
    let observed: Vec<_> = variable
        .dimensions()
        .iter()
        .map(|dimension| dimension.name())
        .collect();
    if variable.dtype() != &dtype || observed != dimensions || variable.shape() != shape {
        return Err(format!("{name} has type {:?}, dimensions {observed:?} and shape {:?}; expected {dtype:?}, {dimensions:?} and {shape:?}", variable.dtype(), variable.shape()));
    }
    Ok(())
}

fn load_packs(request: &Request) -> Result<Vec<Pack>, String> {
    validate_request(request)?;
    let positions: HashMap<_, _> = request
        .member_order
        .iter()
        .copied()
        .enumerate()
        .map(|(position, member)| (member, position))
        .collect();
    let mut seen = HashSet::new();
    let mut packs = Vec::with_capacity(request.packs.len());
    for pack in &request.packs {
        if !pack.path.is_absolute() || pack.member_ids.is_empty() {
            return Err("diagnostic packs need absolute paths and nonempty member_ids".into());
        }
        let mut placement = Vec::with_capacity(pack.member_ids.len());
        for member in &pack.member_ids {
            let position = positions.get(member).ok_or_else(|| {
                format!("diagnostic pack member {member} is outside member_order")
            })?;
            if !seen.insert(*member) {
                return Err(format!(
                    "diagnostic member {member} occurs in more than one pack slot"
                ));
            }
            placement.push(*position);
        }
        let file = netcrust::open(&pack.path)
            .map_err(|error| format!("open {}: {error}", pack.path.display()))?;
        if string_attribute(&file, "ensemble_diagnostic_contract")? != PACK_CONTRACT {
            return Err(format!(
                "{} is not a {PACK_CONTRACT} pack",
                pack.path.display()
            ));
        }
        if string_attribute(&file, "valid_time")? != request.valid_time {
            return Err(format!(
                "{} valid_time differs from the requested hour",
                pack.path.display()
            ));
        }
        typed_shape(
            &file,
            "member_ids",
            DataType::U64,
            &["pack_member"],
            &[pack.member_ids.len()],
        )?;
        let stored = file
            .read_array::<u64>("member_ids")
            .map_err(|error| format!("read member_ids: {error}"))?;
        if stored.iter().copied().ne(pack.member_ids.iter().copied()) {
            return Err(format!(
                "{} stored member_ids differ from the requested pack roster",
                pack.path.display()
            ));
        }
        let shape = [pack.member_ids.len(), request.shape[0], request.shape[1]];
        for field in &request.fields {
            typed_shape(
                &file,
                &field.field,
                DataType::F32,
                &["pack_member", "south_north", "west_east"],
                &shape,
            )?;
        }
        packs.push(Pack {
            file,
            positions: placement,
        });
    }
    if seen.len() != request.member_order.len() {
        return Err("diagnostic packs do not cover the complete member_order roster".into());
    }
    Ok(packs)
}

fn member_values(
    packs: &[Pack],
    field: &str,
    members: usize,
    cells: usize,
) -> Result<Vec<f32>, String> {
    let mut values = vec![MISSING; members * cells];
    for pack in packs {
        let array = pack
            .file
            .read_array::<f32>(field)
            .map_err(|error| format!("read {field}: {error}"))?;
        let source = array
            .as_slice()
            .ok_or_else(|| format!("{field} diagnostic is not contiguous"))?;
        for (local, &position) in pack.positions.iter().enumerate() {
            values[position * cells..(position + 1) * cells]
                .copy_from_slice(&source[local * cells..(local + 1) * cells]);
        }
    }
    Ok(values)
}

/// The least value a member brings to the mean, the spread and the matched mean of a field: `COUNTED_FROM` in
/// batch_products.py, the same table. Echo below 0 dBZ counts as 0: the cloud schemes write "no echo" as 0 (NSSL), -20,
/// -35 or -99 dBZ, and averaged as written that word alone made a spread of 11 dB under a clear sky with one NSSL member
/// of ten. The smallest and largest member, chances, paintballs and stamps keep the members' own values.
fn counted_from(field: &str) -> f32 {
    if field == "refl" { 0.0 } else { f32::NEG_INFINITY }
}

fn counted(value: f32, lowest: f32) -> f32 {
    if cuda_float(value) < lowest { lowest } else { value }
}

fn statistics(values: &[f32], cell: usize, cells: usize, members: usize, lowest: f32) -> Statistics {
    let mut finite = 0u32;
    let mut total = 0.0f64;
    let mut minimum = values[cell];
    let mut maximum = minimum;
    for member in 0..members {
        let value = values[member * cells + cell];
        if value.is_finite() {
            finite += 1;
            total += cuda_promote(counted(value, lowest));
            // PTX compares flushed operands, then stores the original word.
            // Strict comparisons retain the first signed zero/subnormal tie.
            if cuda_float(value) < cuda_float(minimum) {
                minimum = value;
            }
            if cuda_float(value) > cuda_float(maximum) {
                maximum = value;
            }
        }
    }
    if finite != members as u32 {
        return Statistics {
            mean: MISSING,
            spread: MISSING,
            minimum: MISSING,
            maximum: MISSING,
            finite_count: finite,
        };
    }
    let average = total / members as f64;
    let mut deviations = 0.0f64;
    for member in 0..members {
        let delta = cuda_promote(counted(values[member * cells + cell], lowest)) - average;
        let squared = delta * delta;
        deviations += squared;
    }
    Statistics {
        mean: cuda_demote(average),
        spread: if members == 1 {
            0.0
        } else {
            cuda_demote((deviations / (members - 1) as f64).sqrt())
        },
        minimum,
        maximum,
        finite_count: finite,
    }
}

fn probability(
    values: &[f32],
    cell: usize,
    cells: usize,
    members: usize,
    threshold: f32,
    relation: Comparison,
    complete: bool,
) -> f32 {
    if !complete {
        return MISSING;
    }
    let mut count = 0u32;
    for member in 0..members {
        let value = values[member * cells + cell];
        if value.is_finite() && relation.selected(value, threshold) {
            count += 1;
        }
    }
    cuda_demote(f64::from(count) / members as f64)
}

// Equal declared masses use the original arithmetic, including float rounding.
fn scaled_weights(request: &Request) -> Option<Vec<f64>> {
    request.member_weights.as_ref().and_then(|weights| {
        if weights.iter().all(|w| *w == weights[0]) { return None; }
        let scale = weights.iter().copied().fold(0.0, f64::max);
        Some(weights.iter().map(|w| w / scale).collect())
    })
}

fn weighted_statistics(values: &[f32], cell: usize, cells: usize, members: usize,
                       weights: Option<&[f64]>, lowest: f32) -> Statistics {
    let Some(weights) = weights else { return statistics(values, cell, cells, members, lowest); };
    let mut stat = statistics(values, cell, cells, members, lowest);
    if stat.finite_count != members as u32 { return stat; }
    let mut total = 0.0;
    let mut mass = 0.0;
    let mut pairs = 0.0;
    for (member, &w) in weights.iter().enumerate() {
        total += w * cuda_promote(counted(values[member * cells + cell], lowest));
        pairs += mass * w;
        mass += w;
    }
    let mean = total / mass;
    let mut deviations = 0.0;
    for (member, &w) in weights.iter().enumerate() {
        let delta = cuda_promote(counted(values[member * cells + cell], lowest)) - mean;
        deviations += w * (delta * delta);
    }
    stat.mean = cuda_demote(mean);
    // One member with all the weight has no spread (its pairs weigh nothing: 0 / 0).
    stat.spread = if pairs > 0.0 { cuda_demote((deviations / (2.0 * pairs / mass)).sqrt()) } else { 0.0 };
    stat
}

fn weighted_probability(values: &[f32], cell: usize, cells: usize, members: usize,
                        threshold: f32, relation: Comparison, complete: bool,
                        weights: Option<&[f64]>) -> f32 {
    let Some(weights) = weights else { return probability(values, cell, cells, members, threshold, relation, complete); };
    if !complete { return MISSING; }
    let mut mass = 0.0;
    let mut event = 0.0;
    for (member, &w) in weights.iter().enumerate() {
        mass += w;
        if relation.selected(values[member * cells + cell], threshold) { event += w; }
    }
    cuda_demote(event / mass)
}

// Ensemble percentiles (experimental, opt-in), the same arithmetic as batch_products._PERCENTILE_SOURCE.
//
// Members are ordered by value, ties by member index (a stable sort). With equal weights the p-th percentile of n
// members is numpy's default ("linear", Hyndman and Fan type 7): h = (n - 1) * p / 100, k = floor(h), and
// x(k) + (h - k) * (x(k+1) - x(k)) between the order statistics x(0) <= ... <= x(n-1).
// With unequal member weights w it is Akinshin's weighted type 7 (arXiv 2304.07265). The members lie end to end in the
// order of their values, each as long as its weight, W long in all; the percentile is the mean of what lies in the window
// of length L = sum(w^2) / W that begins at (W - L) * p / 100, each value counted by the length of it inside. With equal
// weights L is one member and the window holds x(k) and x(k+1): type 7 again. Members of one value lie in the order of
// their weights and every sum runs in that order, so the numbering of the members changes no bit; a member of small
// weight moves the result by a small amount only, a member of no weight not at all.
// A cell where any member is not finite is the canonical NaN, as mean, min and max are.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    // numpy's _lerp: from the nearer end, so t = 1 gives b exactly.
    let d = b - a;
    if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
}

fn percentile_order(values: &[f32], cell: usize, cells: usize, members: usize,
                    weights: Option<&[f64]>, order: &mut Vec<(f32, usize)>) {
    order.clear();
    for member in 0..members {
        if weights.is_some_and(|w| w[member] <= 0.0) { continue; }
        order.push((cuda_float(values[member * cells + cell]), member));
    }
    // Finite keys: partial_cmp never fails; sort_by is stable, so equal members keep their order. Of unequal weights the
    // lighter member of one value comes first.
    order.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite member values")
        .then_with(|| weights.map_or(std::cmp::Ordering::Equal, |w| w[a.1].total_cmp(&w[b.1]))));
}

fn cell_percentiles(values: &[f32], cell: usize, cells: usize, members: usize, levels: &[f32],
                    weights: Option<&[f64]>, complete: bool, order: &mut Vec<(f32, usize)>, out: &mut [f32]) {
    if !complete {
        out.iter_mut().for_each(|value| *value = MISSING);
        return;
    }
    percentile_order(values, cell, cells, members, weights, order);
    let n = order.len();
    let value = |position: usize| cuda_promote(values[order[position].1 * cells + cell]);
    let Some(weights) = weights else {
        for (slot, &level) in out.iter_mut().zip(levels) {
            let h = (n - 1) as f64 * (f64::from(level) / 100.0);
            let lo = (h.floor() as usize).min(n - 1);
            let hi = (lo + 1).min(n - 1);
            *slot = cuda_demote(lerp(value(lo), value(hi), h - lo as f64));
        }
        return;
    };
    // The whole length W and the window's, summed in the members' order of value.
    let (mut total, mut squares) = (0.0f64, 0.0f64);
    for &(_, member) in order.iter() {
        total += weights[member];
        squares += weights[member] * weights[member];
    }
    let width = squares / total;
    for (slot, &level) in out.iter_mut().zip(levels) {
        let start = f64::from(level) / 100.0 * (total - width);
        let end = start + width;
        let (mut left, mut sum, mut length) = (0.0f64, 0.0f64, 0.0f64);
        for position in 0..n {
            if left >= end { break; }
            let right = left + weights[order[position].1];
            let inside = right.min(end) - left.max(start);
            if inside > 0.0 {
                sum += inside * value(position);
                length += inside;
            }
            left = right;
        }
        *slot = cuda_demote(sum / length);
    }
}

/// The neighbourhood maximum ensemble probability (Schwartz and Sobash 2017), the arithmetic of
/// `batch_products._NEIGHBOURHOOD_SOURCE`'s `ensemble_nmep`: each member is reduced to "the event is somewhere in the
/// disc dy*dy + dx*dx <= r*r around this point", clipped to the grid, then the member fraction is taken. A point where
/// any member is not finite is NaN; a non-finite neighbour is skipped.
///
/// The disc is walked by rows: a cell is hit when, in some row dy, the nearest event cell of that row lies within the
/// disc's half-width there, so one member and threshold costs 2 floor(r) + 1 comparisons a cell. Order of the result:
/// (threshold, y, x), appended to `out` for this radius.
fn neighbourhood_probability(values: &[f32], shape: [usize; 2], members: usize, thresholds: &[f32], relation: Comparison,
                             radius: f64, stats: &[Statistics], weights: Option<&[f64]>, out: &mut Vec<f32>) {
    let [ny, nx] = shape;
    let cells = ny * nx;
    let reach = radius.floor() as i64;
    let radius_sq = radius * radius;
    // Half-width of the disc in the row dy rows away (cells): the largest dx with dy*dy + dx*dx <= r*r.
    let half: Vec<(i64, u32)> = (-reach..=reach).map(|dy| {
        let mut dx = reach;
        while (dy * dy + dx * dx) as f64 > radius_sq { dx -= 1; }
        (dy, dx as u32)
    }).collect();
    let mass = match weights { Some(w) => w.iter().fold(0.0, |sum, w| sum + w), None => members as f64 };
    for &threshold in thresholds {
        let mut hits = vec![0.0f64; cells];
        for member in 0..members {
            let field = &values[member * cells..(member + 1) * cells];
            // Distance along the row to the nearest cell with the event (u32::MAX / 2: none in the row).
            const NONE: u32 = u32::MAX / 2;
            let mut nearest = vec![NONE; cells];
            nearest.par_chunks_mut(nx).zip(field.par_chunks(nx)).for_each(|(row, line)| {
                let mut last = NONE;
                for x in 0..nx {
                    last = if line[x].is_finite() && relation.selected(line[x], threshold) { 0 } else { (last + 1).min(NONE) };
                    row[x] = last;
                }
                for x in (0..nx - 1).rev() { row[x] = row[x].min(row[x + 1] + 1); }
            });
            if nearest.par_iter().all(|&distance| distance >= NONE) { continue; }
            let weight = weights.map_or(1.0, |w| w[member]);
            hits.par_chunks_mut(nx).enumerate().for_each_init(|| vec![false; nx], |found, (y, line)| {
                found.fill(false);
                for &(dy, width) in &half {
                    let other = y as i64 + dy;
                    if other < 0 || other >= ny as i64 { continue; }
                    let row = &nearest[other as usize * nx..(other as usize + 1) * nx];
                    for (hit, &distance) in found.iter_mut().zip(row) { *hit |= distance <= width; }
                }
                for (total, &hit) in line.iter_mut().zip(found.iter()) { if hit { *total += weight; } }
            });
        }
        out.par_extend(hits.par_iter().zip(stats.par_iter()).map(|(&hit, stat)| {
            if stat.finite_count != members as u32 { MISSING } else { cuda_demote(hit / mass) }
        }));
    }
}

fn paintball(
    values: &[f32],
    cell: usize,
    cells: usize,
    members: usize,
    word: usize,
    threshold: f32,
    relation: Comparison,
) -> u64 {
    let mut mask = 0u64;
    for member in word * 64..members.min((word + 1) * 64) {
        let value = values[member * cells + cell];
        if value.is_finite() && relation.selected(value, threshold) {
            mask |= 1u64 << (member - word * 64);
        }
    }
    mask
}

fn spaghetti(
    values: &[f32],
    cell: usize,
    member: usize,
    shape: [usize; 2],
    threshold: f32,
    relation: Comparison,
) -> u8 {
    let [ny, nx] = shape;
    let top = member * ny * nx + (cell / (nx - 1)) * nx + cell % (nx - 1);
    let corners = [
        values[top],
        values[top + 1],
        values[top + nx + 1],
        values[top + nx],
    ];
    if corners.iter().any(|value| !value.is_finite()) {
        return 255;
    }
    corners
        .iter()
        .enumerate()
        .fold(0, |code, (corner, &value)| {
            code | if relation.selected(value, threshold) {
                1 << corner
            } else {
                0
            }
        })
}

trait StoredWord: Copy {
    const DTYPE: &'static str;
    const BYTES: usize;
    fn append(self, buffer: &mut Vec<u8>);
}
impl StoredWord for f32 {
    const DTYPE: &'static str = "<f4";
    const BYTES: usize = 4;
    fn append(self, buffer: &mut Vec<u8>) {
        buffer.extend_from_slice(&self.to_bits().to_le_bytes());
    }
}
impl StoredWord for u32 {
    const DTYPE: &'static str = "<u4";
    const BYTES: usize = 4;
    fn append(self, buffer: &mut Vec<u8>) {
        buffer.extend_from_slice(&self.to_le_bytes());
    }
}
impl StoredWord for u64 {
    const DTYPE: &'static str = "<u8";
    const BYTES: usize = 8;
    fn append(self, buffer: &mut Vec<u8>) {
        buffer.extend_from_slice(&self.to_le_bytes());
    }
}
impl StoredWord for u8 {
    const DTYPE: &'static str = "|u1";
    const BYTES: usize = 1;
    fn append(self, buffer: &mut Vec<u8>) {
        buffer.push(self);
    }
}

fn write_buffer<T: StoredWord>(
    directory: &Path,
    field: &str,
    kind: &str,
    shape: Vec<usize>,
    values: impl IntoIterator<Item = T>,
) -> Result<BufferReceipt, String> {
    let elements = checked_elements(&shape)?;
    let bytes = elements
        .checked_mul(T::BYTES)
        .ok_or("diagnostic buffer byte count overflow")?;
    let path = directory.join(format!("{field}-{kind}.bin"));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|error| format!("create {}: {error}", path.display()))?;
    let mut writer = BufWriter::new(file);
    let mut hash = Sha256::new();
    let mut chunk = Vec::with_capacity(65536);
    let mut count = 0usize;
    for value in values {
        count += 1;
        if count > elements {
            return Err(format!("{field}:{kind} has more values than its shape"));
        }
        value.append(&mut chunk);
        if chunk.len() == 65536 {
            writer
                .write_all(&chunk)
                .map_err(|error| error.to_string())?;
            hash.update(&chunk);
            chunk.clear();
        }
    }
    if count != elements {
        return Err(format!(
            "{field}:{kind} has {count} values, expected {elements}"
        ));
    }
    writer
        .write_all(&chunk)
        .map_err(|error| error.to_string())?;
    hash.update(&chunk);
    writer.flush().map_err(|error| error.to_string())?;
    Ok(BufferReceipt {
        name: format!("{field}:{kind}"),
        path,
        dtype: T::DTYPE,
        shape,
        bytes,
        sha256: format!("{:x}", hash.finalize()),
    })
}

// Global intensity distribution matched to the mean's spatial ranks. Equal
// mean ranks share their assigned intensities, avoiding row-major artifacts.
fn probability_matched_mean(values: &[f32], means: &[f32]) -> Vec<f32> {
    // Only the cells every member holds, the cells the ranks are made over. THE BREAKAGE THIS PREVENTS (23 Dec 2026): in
    // a set with hex members, empty outside their core, the whole-map members' values from outside it were dealt to the
    // cells inside: 58.8 mm of rain where no member had more than 25.2.
    let cells = means.len();
    let mut pool: Vec<f32> = values.par_iter().enumerate()
        .filter(|&(i, v)| v.is_finite() && means[i % cells].is_finite()).map(|(_, &v)| v).collect();
    pool.par_sort_unstable_by(|a, b| b.total_cmp(a));
    let mut order: Vec<usize> = (0..means.len()).into_par_iter().filter(|&i| means[i].is_finite()).collect();
    order.par_sort_unstable_by(|&a, &b| means[b].total_cmp(&means[a]).then(a.cmp(&b)));
    let mut out = vec![f32::NAN; means.len()];
    let mut start = 0;
    while start < order.len() && !pool.is_empty() {
        let mut end = start + 1;
        while end < order.len() && means[order[start]] == means[order[end]] { end += 1; }
        let sum: f64 = (start..end)
            .map(|rank| f64::from(pool[rank * pool.len() / order.len()])).sum();
        let matched = (sum / (end - start) as f64) as f32;
        for &cell in &order[start..end] { out[cell] = matched; }
        start = end;
    }
    hold_to_members(&mut out, values, None);
    out
}

// NOAA's HREF rule (pmatch_mean): a cell gets no more than its strongest member there and no less than its weakest. The
// ranks are made over the whole map at once: without it one member's 58.8 mm in Mississippi was drawn in Kansas, 800 km
// away, where no member had more than 40.8.
// A member of no weight does not count here either.
fn hold_to_members(out: &mut [f32], values: &[f32], weights: Option<&[f64]>) {
    let cells = out.len();
    out.par_iter_mut().enumerate().filter(|(_, v)| v.is_finite()).for_each(|(cell, v)| {
        let at = || values.iter().skip(cell).step_by(cells).enumerate()
            .filter(|(member, _)| weights.is_none_or(|w| w[*member] > 0.0)).map(|(_, &value)| value);
        *v = (*v).min(at().fold(f32::NEG_INFINITY, f32::max)).max(at().fold(f32::INFINITY, f32::min));
    });
}

fn weighted_pmm(values: &[f32], means: &[f32], weights: Option<&[f64]>) -> Vec<f32> {
    let Some(weights) = weights else { return probability_matched_mean(values, means); };
    let cells = means.len();
    let mut pool: Vec<_> = values.iter().copied().enumerate().filter(|(i, v)| v.is_finite() && means[i % cells].is_finite())
        .map(|(i, v)| (v, weights[i / cells], i)).collect();
    pool.par_sort_unstable_by(|a,b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
    let mut cumulative = Vec::with_capacity(pool.len());
    let mut mass = 0.0;
    for (_, w, _) in &pool { mass += w; cumulative.push(mass); }
    let mut order: Vec<_> = (0..cells).filter(|&i| means[i].is_finite()).collect();
    order.par_sort_unstable_by(|&a,&b| means[b].total_cmp(&means[a]).then(a.cmp(&b)));
    let mut out = vec![MISSING; cells];
    let mut start = 0;
    while start < order.len() && !pool.is_empty() {
        let mut end = start + 1;
        while end < order.len() && means[order[start]] == means[order[end]] { end += 1; }
        let sum: f64 = (start..end).map(|rank| {
            let target = rank as f64 * (mass / order.len() as f64);
            let pick = cumulative.partition_point(|v| *v <= target).min(pool.len()-1);
            f64::from(pool[pick].0)
        }).sum();
        let value = (sum / (end-start) as f64) as f32;
        for &cell in &order[start..end] { out[cell] = value; }
        start = end;
    }
    hold_to_members(&mut out, values, Some(weights));
    out
}

fn reduce(request: &Request, output: &Path) -> Result<Receipt, String> {
    // Validate every pack and requested plane before creating any output.
    let packs = load_packs(request)?;
    fs::create_dir(output).map_err(|error| {
        format!(
            "create new reducer output directory {}: {error}",
            output.display()
        )
    })?;
    let output = output.canonicalize().map_err(|error| error.to_string())?;
    let members = request.member_order.len();
    let cells = checked_elements(&request.shape)?;
    let weights = scaled_weights(request);
    let mut buffers = Vec::new();
    for field in &request.fields {
        let values = member_values(&packs, &field.field, members, cells)?;
        let lowest = counted_from(&field.field);
        let stats: Vec<_> = (0..cells)
            .into_par_iter()
            .map(|cell| weighted_statistics(&values, cell, cells, members, weights.as_deref(), lowest))
            .collect();
        let shape = request.shape.to_vec();
        if matches!(field.field.as_str(), "refl" | "rain_total") {
            let means: Vec<_> = stats.iter().map(|stat| stat.mean).collect();
            let ranked: Vec<_> = values.par_iter().map(|&value| counted(value, lowest)).collect();
            buffers.push(write_buffer(&output, &field.field, "pmm", shape.clone(),
                                      weighted_pmm(&ranked, &means, weights.as_deref()))?);
        }
        for (index, kind) in ["mean", "spread", "min", "max"].into_iter().enumerate() {
            buffers.push(write_buffer(
                &output,
                &field.field,
                kind,
                shape.clone(),
                stats.iter().map(|stat| {
                    [stat.mean, stat.spread, stat.minimum, stat.maximum][index]
                }),
            )?);
        }
        buffers.push(write_buffer(
            &output,
            &field.field,
            "finite_count",
            shape,
            stats.iter().map(|stat| stat.finite_count),
        )?);
        let thresholds: Vec<_> = field
            .threshold_bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        if !thresholds.is_empty() {
            buffers.push(write_buffer(
                &output,
                &field.field,
                "thresholds",
                vec![thresholds.len()],
                thresholds.iter().copied(),
            )?);
            let probabilities: Vec<_> = (0..thresholds.len() * cells)
                .into_par_iter()
                .map(|index| {
                    let cell = index % cells;
                    weighted_probability(
                        &values,
                        cell,
                        cells,
                        members,
                        thresholds[index / cells],
                        field.comparison,
                        stats[cell].finite_count == members as u32,
                        weights.as_deref(),
                    )
                })
                .collect();
            buffers.push(write_buffer(
                &output,
                &field.field,
                "probability",
                vec![thresholds.len(), request.shape[0], request.shape[1]],
                probabilities,
            )?);
        }
        let levels: Vec<f32> = field.percentile_bits.iter().copied().map(f32::from_bits).collect();
        if !levels.is_empty() {
            buffers.push(write_buffer(
                &output,
                &field.field,
                "percentiles",
                vec![levels.len()],
                levels.iter().copied(),
            )?);
            // Cell-major while reducing (one member order per cell), written level-major (P, ny, nx).
            let mut by_cell = vec![0.0f32; cells * levels.len()];
            by_cell
                .par_chunks_mut(levels.len())
                .enumerate()
                .for_each_init(
                    || Vec::with_capacity(members),
                    |order, (cell, out)| {
                        cell_percentiles(&values, cell, cells, members, &levels, weights.as_deref(),
                                         stats[cell].finite_count == members as u32, order, out)
                    },
                );
            let count = levels.len();
            buffers.push(write_buffer(
                &output,
                &field.field,
                "percentile",
                vec![count, request.shape[0], request.shape[1]],
                (0..count * cells).map(|index| by_cell[(index % cells) * count + index / cells]),
            )?);
        }
        if !field.nmep_cell_bits.is_empty() {
            let mut planes = Vec::with_capacity(field.nmep_cell_bits.len() * thresholds.len() * cells);
            for &bits in &field.nmep_cell_bits {
                neighbourhood_probability(&values, request.shape, members, &thresholds, field.comparison,
                                          f64::from_bits(bits), &stats, weights.as_deref(), &mut planes);
            }
            buffers.push(write_buffer(
                &output,
                &field.field,
                "nmep",
                vec![field.nmep_cell_bits.len(), thresholds.len(), request.shape[0], request.shape[1]],
                planes,
            )?);
        }
        if field.paintball {
            let words = members.div_ceil(64);
            let masks: Vec<_> = (0..thresholds.len() * words * cells)
                .into_par_iter()
                .map(|index| {
                    paintball(
                        &values,
                        index % cells,
                        cells,
                        members,
                        (index / cells) % words,
                        thresholds[index / (words * cells)],
                        field.comparison,
                    )
                })
                .collect();
            buffers.push(write_buffer(
                &output,
                &field.field,
                "paintball",
                vec![thresholds.len(), words, request.shape[0], request.shape[1]],
                masks,
            )?);
        }
        if field.spaghetti {
            let contour_cells = (request.shape[0] - 1) * (request.shape[1] - 1);
            let crossings: Vec<_> = (0..thresholds.len() * members * contour_cells)
                .into_par_iter()
                .map(|index| {
                    spaghetti(
                        &values,
                        index % contour_cells,
                        (index / contour_cells) % members,
                        request.shape,
                        thresholds[index / (members * contour_cells)],
                        field.comparison,
                    )
                })
                .collect();
            buffers.push(write_buffer(
                &output,
                &field.field,
                "spaghetti",
                vec![
                    thresholds.len(),
                    members,
                    request.shape[0] - 1,
                    request.shape[1] - 1,
                ],
                crossings,
            )?);
        }
        if field.postage_stamp {
            buffers.push(write_buffer(
                &output,
                &field.field,
                "members",
                vec![members, request.shape[0], request.shape[1]],
                values,
            )?);
        }
    }
    let raw = request.member_weights.clone().unwrap_or_else(|| vec![1.0; members]);
    let scale = raw.iter().copied().fold(0.0, f64::max);
    let sum: f64 = raw.iter().map(|w| w/scale).sum();
    let normalized = raw.iter().map(|w| (w/scale)/sum).collect();
    Ok(Receipt {
        member_weights: raw,
        normalized_member_weights: normalized,
        schema: RESPONSE_SCHEMA,
        members,
        shape: request.shape,
        buffers,
    })
}

/// Shared `rw_ensbatch` and `rw_wrfbatch` diagnostic CLI dispatch.
pub fn cli(args: &[String]) -> Result<(), String> {
    if args.len() != 4 || args[0] != "--ensemble-diagnostic-reduce" || args[2] != "--out-dir" {
        return Err(
            "usage: --ensemble-diagnostic-reduce REQUEST.json --out-dir NEW_DIRECTORY".into(),
        );
    }
    let bytes = fs::read(&args[1]).map_err(|error| format!("read diagnostic request: {error}"))?;
    let request: Request = serde_json::from_slice(&bytes)
        .map_err(|error| format!("parse diagnostic request: {error}"))?;
    let receipt = reduce(&request, Path::new(&args[3]))?;
    println!(
        "{}",
        serde_json::to_string(&receipt).map_err(|error| error.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The statistics of a field whose members count as they are.
    fn statistics(values: &[f32], cell: usize, cells: usize, members: usize) -> Statistics {
        super::statistics(values, cell, cells, members, f32::NEG_INFINITY)
    }

    fn weighted_statistics(values: &[f32], cell: usize, cells: usize, members: usize, weights: Option<&[f64]>) -> Statistics {
        super::weighted_statistics(values, cell, cells, members, weights, f32::NEG_INFINITY)
    }

    /// The disc by its definition: every offset with dy*dy + dx*dx <= r*r, clipped to the grid.
    fn nmep_by_definition(values: &[f32], shape: [usize; 2], members: usize, threshold: f32, relation: Comparison,
                          radius: f64, weights: Option<&[f64]>) -> Vec<f32> {
        let [ny, nx] = shape;
        let cells = ny * nx;
        let reach = radius.floor() as i64;
        (0..cells).map(|cell| {
            if (0..members).any(|m| !values[m * cells + cell].is_finite()) { return MISSING; }
            let (y, x) = ((cell / nx) as i64, (cell % nx) as i64);
            let (mut hit, mut mass) = (0.0f64, 0.0f64);
            for m in 0..members {
                let w = weights.map_or(1.0, |w| w[m]);
                mass += w;
                let found = (-reach..=reach).any(|dy| (-reach..=reach).any(|dx| {
                    let (yy, xx) = (y + dy, x + dx);
                    (dy * dy + dx * dx) as f64 <= radius * radius && yy >= 0 && xx >= 0 && yy < ny as i64 && xx < nx as i64
                        && { let v = values[m * cells + yy as usize * nx + xx as usize]; v.is_finite() && relation.selected(v, threshold) }
                }));
                if found { hit += w; }
            }
            cuda_demote(hit / mass)
        }).collect()
    }

    #[test]
    fn neighbourhood_chances_match_their_definition() {
        let shape = [23usize, 31usize];
        let (members, cells) = (5usize, shape[0] * shape[1]);
        let mut seed = 20261220u64;
        let mut next = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as f32 / 2147483648.0 };
        let mut values: Vec<f32> = (0..members * cells).map(|_| next() * 60.0).collect();
        values[17] = f32::NAN;
        values[2 * cells + 400] = f32::NAN;
        let weights = [1.0, 0.5, 0.25, 1.0, 0.75];
        for weights in [None, Some(&weights[..])] {
            let stats: Vec<_> = (0..cells).map(|cell| weighted_statistics(&values, cell, cells, members, weights)).collect();
            for relation in [Comparison::Ge, Comparison::Gt, Comparison::Le, Comparison::Lt] {
                for radius in [1.0, 2.5, 5.0, 13.333] {
                    let thresholds = match relation { Comparison::Ge | Comparison::Gt => [59.0f32, 59.9], _ => [0.6f32, 0.05] };
                    let mut got = Vec::new();
                    neighbourhood_probability(&values, shape, members, &thresholds, relation, radius, &stats, weights, &mut got);
                    let want: Vec<f32> = thresholds.iter().flat_map(|&t| nmep_by_definition(&values, shape, members, t, relation, radius, weights)).collect();
                    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{relation:?} {radius}");
                }
            }
        }
    }

    #[test]
    fn pmm_preserves_missing_cells_and_averages_tied_ranks() {
        let values = [100.0, 1.0, f32::NAN, 90.0, 2.0, f32::NAN];
        let result = probability_matched_mean(&values, &[95.0, 1.5, f32::NAN]);
        assert_eq!(&result[..2], &[100.0, 2.0]);
        assert!(result[2].is_nan());
        assert_eq!(probability_matched_mean(&[4.0, 0.0, 0.0, 4.0], &[2.0, 2.0]), vec![2.0, 2.0]);
    }

    /// Breakage this prevents (hex and ArWen members in one set, 23 Dec 2026): the second member ends after cell 1; the
    /// first member's 60 mm in cell 2 was drawn in cell 0, where the members have 10 and 12.
    #[test]
    fn pmm_takes_nothing_from_a_cell_it_does_not_draw() {
        let values = [10.0, 1.0, 60.0, 12.0, 3.0, f32::NAN];
        let means = [11.0, 2.0, f32::NAN];
        for weights in [None, Some(&[1.0, 2.0][..])] {
            let result = weighted_pmm(&values, &means, weights);
            assert_eq!(result[0], 12.0, "{weights:?}");
            assert!(result[1] <= 3.0 && result[2].is_nan(), "{weights:?} {result:?}");
        }
        // The pool of the two cells is 90, 50, 10, 1: the second cell gets 10 (with the 60 among them it got 50, which
        // its own members allow).
        let values = [10.0, 1.0, 60.0, 90.0, 50.0, f32::NAN];
        assert_eq!(probability_matched_mean(&values, &[50.0, 25.5, f32::NAN])[..2], [90.0, 10.0]);
    }

    /// A member left out by its weight (--family-weights ai=1,physics=0) does not widen the hold: cell 0 has 5 and 6 in the
    /// members that count, 90 in the one that does not, and gets no 50 from cell 1.
    #[test]
    fn pmm_is_held_by_the_members_that_count() {
        let values = [5.0, 50.0, 6.0, 0.0, 90.0, 0.0f32];
        assert_eq!(weighted_pmm(&values, &[30.0, 25.0], Some(&[1.0, 1.0, 0.0])), vec![6.0, 5.0]);
    }

    /// Breakage this prevents (22 Dec 2026, rain): the strongest value of the map was dealt to the cell with the largest
    /// mean, 800 km from the member that made it. Here member 0 has 60 in cell 3 alone; the mean is largest in cell 0,
    /// where the members have 20 to 30.
    #[test]
    fn pmm_stays_between_the_weakest_and_the_strongest_member_of_the_cell() {
        let values = [30.0, 0.0, 0.0, 60.0, 20.0, 2.0, 0.0, 0.0, 28.0, 4.0, 1.0, 0.0f32];
        let (cells, members) = (4, 3);
        for weights in [None, Some(&[1.0, 2.0, 3.0][..])] {
            let means: Vec<f32> = (0..cells).map(|c| weighted_statistics(&values, c, cells, members, weights).mean).collect();
            let result = weighted_pmm(&values, &means, weights);
            for (cell, &v) in result.iter().enumerate() {
                let at: Vec<f32> = (0..members).map(|m| values[m * cells + cell]).collect();
                let (low, high) = (at.iter().copied().fold(f32::INFINITY, f32::min), at.iter().copied().fold(0.0, f32::max));
                assert!(low <= v && v <= high, "{weights:?} cell {cell}: {v} outside {low} to {high}");
            }
            assert_eq!(result[0], 30.0, "{weights:?}");
        }
    }

    /// Breakage this prevents: one NSSL member writes 0 dBZ where the others write -35, and the spread was 11 dB with
    /// nothing in the sky.
    #[test]
    fn echo_below_zero_counts_as_zero_in_mean_and_spread_only() {
        let mut sky = [-35.0f32; 10];
        sky[3] = 0.0;
        sky[4] = -99.0;
        let lowest = counted_from("refl");
        let weights: Vec<f64> = (1..=10).map(f64::from).collect();
        for weights in [None, Some(&weights[..])] {
            let stat = super::weighted_statistics(&sky, 0, 1, 10, weights, lowest);
            assert_eq!((stat.mean, stat.spread), (0.0, 0.0));
            assert_eq!((stat.minimum, stat.maximum), (-99.0, 0.0), "the smallest and largest member are as written");
        }
        let stat = super::statistics(&[-35.0, 40.0], 0, 1, 2, lowest);
        assert_eq!((stat.mean, stat.minimum), (20.0, -35.0));
        for field in ["t2", "dewpoint2", "cin", "rain_total"] {
            assert_eq!(super::statistics(&[-35.0, 40.0], 0, 1, 2, counted_from(field)).mean, 2.5, "{field}");
        }
    }

    struct Fixture {
        root: PathBuf,
        files: Vec<PathBuf>,
        directories: Vec<PathBuf>,
    }

    impl Fixture {
        fn new() -> Self {
            // Parallel tests read one clock tick on the 2.8.6 windows-2025 runner and collided on this name; the counter keeps each call distinct.
            static NEXT_SCRATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let root = std::env::current_dir().unwrap().join(format!(
                ".ensemble-reduce-test-{}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT_SCRATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            ));
            fs::create_dir(&root).unwrap();
            Self {
                root,
                files: Vec::new(),
                directories: Vec::new(),
            }
        }

        fn pack(
            &mut self,
            name: &str,
            ids: &[u64],
            values: &[f32],
            numeric_time: bool,
            double_field: bool,
        ) -> PathBuf {
            use netcdf_writer::{AttrValue, NcFormat, NcType, NcWriter, Schema, VarData};
            let path = self.root.join(name);
            let mut schema = Schema::new(NcFormat::Cdf5);
            let member = schema.def_dim("pack_member", ids.len(), false).unwrap();
            let y = schema.def_dim("south_north", 2, false).unwrap();
            let x = schema.def_dim("west_east", 2, false).unwrap();
            schema
                .put_global_attr(
                    "ensemble_diagnostic_contract",
                    AttrValue::Text(PACK_CONTRACT.into()),
                )
                .unwrap();
            let time = if numeric_time {
                AttrValue::Ints(vec![1])
            } else {
                AttrValue::Text("2026-10-04T00:00:00Z".into())
            };
            schema.put_global_attr("valid_time", time).unwrap();
            let roster = schema
                .def_var("member_ids", NcType::UInt64, &[member])
                .unwrap();
            let field = schema
                .def_var(
                    "temperature2",
                    if double_field {
                        NcType::Double
                    } else {
                        NcType::Float
                    },
                    &[member, y, x],
                )
                .unwrap();
            let mut writer = NcWriter::create(&path, schema).unwrap();
            writer.write_var(roster, VarData::U64(ids)).unwrap();
            if double_field {
                let promoted: Vec<_> = values.iter().copied().map(f64::from).collect();
                writer.write_var(field, VarData::F64(&promoted)).unwrap();
            } else {
                writer.write_var(field, VarData::F32(values)).unwrap();
            }
            writer.finish().unwrap();
            self.files.push(path.clone());
            path
        }

        fn outputs(&mut self, directory: PathBuf, receipt: &Receipt) {
            self.files
                .extend(receipt.buffers.iter().map(|buffer| buffer.path.clone()));
            self.directories.push(directory);
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            // Only exact files and directories created by this fixture are removed.
            for path in self.files.iter().rev() {
                fs::remove_file(path).unwrap();
            }
            for path in self.directories.iter().rev() {
                fs::remove_dir(path).unwrap();
            }
            fs::remove_dir(&self.root).unwrap();
        }
    }

    fn request() -> Request {
        serde_json::from_value(serde_json::json!({
            "schema": REQUEST_SCHEMA, "member_order": [9, 3], "shape": [2, 2],
            "valid_time": "2026-10-04T00:00:00Z", "packs": [{"path": "/pack.nc", "member_ids": [3, 9]}],
            "fields": [{"field": "temperature2", "threshold_bits": [1.0f32.to_bits()],
                "comparison": "ge", "paintball": true, "spaghetti": true, "postage_stamp": true}]
        })).unwrap()
    }

    /// numpy.percentile(x, p) ("linear", type 7) written out plainly, in f64.
    fn type7(sorted: &[f64], p: f64) -> f64 {
        let h = (sorted.len() - 1) as f64 * (p / 100.0);
        let lo = h.floor() as usize;
        let hi = (lo + 1).min(sorted.len() - 1);
        let t = h - lo as f64;
        let d = sorted[hi] - sorted[lo];
        if t >= 0.5 { sorted[hi] - d * (1.0 - t) } else { sorted[lo] + d * t }
    }

    fn one_cell(values: &[f32], levels: &[f32], weights: Option<&[f64]>) -> Vec<f32> {
        let mut out = vec![0.0; levels.len()];
        let mut order = Vec::new();
        let complete = values.iter().all(|v| v.is_finite());
        cell_percentiles(values, 0, 1, values.len(), levels, weights, complete, &mut order, &mut out);
        out
    }

    #[test]
    fn percentiles_are_numpy_type_7_with_ties_and_any_roster_size() {
        let levels = [10.0f32, 25.0, 50.0, 75.0, 90.0, 0.0, 100.0];
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        for members in [1usize, 2, 5, 8, 16, 31] {
            for trial in 0..50 {
                let values: Vec<f32> = (0..members).map(|_| {
                    let r = next();
                    // Every third trial draws from four values, so ties are common.
                    if trial % 3 == 0 { (r % 4) as f32 * 2.5 } else { ((r >> 11) as f64 / (1u64 << 53) as f64 * 60.0 - 10.0) as f32 }
                }).collect();
                let mut sorted: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let got = one_cell(&values, &levels, None);
                for (k, &p) in levels.iter().enumerate() {
                    assert_eq!(got[k].to_bits(), (type7(&sorted, f64::from(p)) as f32).to_bits(), "{members} {values:?} p{p}");
                }
                // Equal weights take the same unweighted arithmetic (scaled_weights returns None for them); forced
                // through the weighted form they agree to round-off.
                let weighted = one_cell(&values, &levels, Some(&vec![0.5; members]));
                for (k, &p) in levels.iter().enumerate() {
                    let want = type7(&sorted, f64::from(p));
                    assert!((f64::from(weighted[k]) - want).abs() <= 1e-5 * want.abs().max(1.0), "{members} p{p}");
                }
            }
        }
    }

    #[test]
    fn weighted_percentiles_are_akinshins_type_7_in_any_member_order_and_mask_nonfinite_cells() {
        // x = 0, 10, 20 with w = 1, 2, 1: W = 4, the window is (1 + 4 + 1) / 4 = 1.5 long and begins at 2.5 p / 100.
        // p25 holds 0.625 to 2.125: 0.375 of 0 and 1.125 of 10 = 7.5; p100 holds 2.5 to 4: 0.5 of 10 and 1 of 20.
        let got = one_cell(&[20.0, 0.0, 10.0], &[25.0, 50.0, 75.0, 100.0], Some(&[1.0, 1.0, 2.0]));
        assert_eq!(got, vec![7.5, 10.0, 12.5, (50.0f64 / 3.0) as f32]);
        // Rain of 0 0 0 0 0 4 9 20 mm, one of the dry members with six times the weight: which of the five is listed as
        // the heavy one changes nothing (the 90th percentile moved by 3.2 mm with it).
        let rain = [0.0f32, 0.0, 0.0, 0.0, 0.0, 4.0, 9.0, 20.0];
        let want = one_cell(&rain, &[75.0, 90.0], Some(&[6.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]));
        assert!((want[0] - 0.70).abs() < 0.005 && (want[1] - 4.12).abs() < 0.005, "{want:?}");
        for heavy in 1..5 {
            let mut weights = [1.0; 8];
            weights[heavy] = 6.0;
            let mut mixed = rain;
            mixed.reverse();
            weights.reverse();
            assert_eq!(one_cell(&mixed, &[75.0, 90.0], Some(&weights)), want);
        }
        // A member with a billionth of the weight is not an end of the range; one with 99 percent of it is nearly all.
        let faint = one_cell(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 50.0], &[90.0],
                             Some(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e-9]));
        assert!((faint[0] - 8.2).abs() < 1e-5, "{faint:?}");
        let mut weights = [0.01 / 9.0; 10];
        weights[4] = 0.99;
        let most = one_cell(&[0.0, 0.0, 5.0, 8.0, 10.0, 12.0, 14.0, 20.0, 30.0, 40.0], &[10.0, 90.0], Some(&weights));
        assert!(most.iter().all(|v| (v - 10.0).abs() < 0.2), "{most:?}");
        // A member of no weight takes no part.
        assert_eq!(one_cell(&[0.0, 10.0, 99.0], &[50.0, 100.0], Some(&[1.0, 1.0, 0.0])), vec![5.0, 10.0]);
        // One member: every level is it.
        assert_eq!(one_cell(&[7.5], &[10.0, 90.0], Some(&[2.0])), vec![7.5, 7.5]);
        for missing in [f32::NAN, f32::INFINITY] {
            for weights in [None, Some(&[1.0, 2.0, 3.0][..])] {
                let got = one_cell(&[1.0, missing, 2.0], &[50.0], weights);
                assert_eq!(got[0].to_bits(), 0x7fc00000);
            }
        }
    }

    #[test]
    fn percentile_request_field_is_optional_and_validated() {
        let mut declared = request();
        assert!(declared.fields[0].percentile_bits.is_empty(), "a default request names no percentile");
        declared.fields[0].percentile_bits = [10.0f32, 50.0, 90.0].map(f32::to_bits).to_vec();
        assert!(validate_request(&declared).is_ok());
        for bad in [[10.0f32, 10.0], [-1.0, 50.0], [50.0, 100.5], [f32::NAN, 1.0]] {
            declared.fields[0].percentile_bits = bad.map(f32::to_bits).to_vec();
            assert!(validate_request(&declared).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn unequal_roster_masses_weight_all_reductions() {
        let weights = [1.0, 3.0];
        let stat = weighted_statistics(&[0.0, 8.0], 0, 1, 2, Some(&weights));
        assert_eq!(stat.mean, 6.0);
        assert_eq!(stat.spread, (32.0f32).sqrt());
        assert_eq!(weighted_probability(&[0.0,8.0], 0,1,2,4.0,Comparison::Ge,true,Some(&weights)), 0.75);
        assert_eq!(weighted_pmm(&[8.0,0.0,4.0,2.0], &[5.0,1.0], Some(&weights)), vec![8.0,2.0]);
        // A family given no mass (ai=1, physics=0) takes no part, and one member with all the weight has no spread.
        let alone = weighted_statistics(&[3.0, 8.0], 0, 1, 2, Some(&[1.0, 0.0]));
        assert_eq!((alone.mean, alone.spread, alone.maximum), (3.0, 0.0, 8.0));
        let mut declared = request();
        for (weights, fine) in [(vec![1.0, 0.0], true), (vec![0.0, 0.0], false), (vec![1.0, -1.0], false), (vec![1.0], false)] {
            declared.member_weights = Some(weights);
            assert_eq!(validate_request(&declared).is_ok(), fine);
        }
    }

    #[test]
    fn statistics_use_serial_double_accumulation_and_sample_spread() {
        let values = [16777216.0, 1.0, -16777216.0];
        let stat = statistics(&values, 0, 1, 3);
        let mut declared = request();
        declared.member_order = vec![0,1,2];
        declared.member_weights = Some(vec![0.25; 3]);
        let weighted = weighted_statistics(&values, 0, 1, 3, scaled_weights(&declared).as_deref());
        assert_eq!(weighted.mean.to_bits(), stat.mean.to_bits());
        assert_eq!(weighted.spread.to_bits(), stat.spread.to_bits());
        assert_eq!(weighted_probability(&values, 0, 1, 3, 0.0, Comparison::Ge, true,
            scaled_weights(&declared).as_deref()).to_bits(),
            probability(&values, 0, 1, 3, 0.0, Comparison::Ge, true).to_bits());
        assert_eq!(stat.mean.to_bits(), ((1.0f64 / 3.0) as f32).to_bits());
        let average = 1.0f64 / 3.0;
        let mut deviations = 0.0f64;
        for value in values {
            let delta = f64::from(value) - average;
            deviations += delta * delta;
        }
        assert_eq!(
            stat.spread.to_bits(),
            ((deviations / 2.0).sqrt() as f32).to_bits()
        );
        assert_eq!(
            (stat.minimum, stat.maximum, stat.finite_count),
            (-16777216.0, 16777216.0, 3)
        );
    }

    #[test]
    fn statistics_mask_any_nonfinite_member_with_the_canonical_nan() {
        for missing in [f32::from_bits(0x7fa01234), f32::INFINITY, f32::NEG_INFINITY] {
            let stat = statistics(&[1.0, missing, 2.0], 0, 1, 3);
            for value in [stat.mean, stat.spread, stat.minimum, stat.maximum] {
                assert_eq!(value.to_bits(), 0x7fc00000);
            }
            assert_eq!(stat.finite_count, 2);
            assert_eq!(
                probability(&[1.0, missing, 2.0], 0, 1, 3, 0.0, Comparison::Ge, false).to_bits(),
                0x7fc00000
            );
            assert_eq!(
                paintball(&[1.0, missing, 2.0], 0, 1, 3, 0, 0.0, Comparison::Ge),
                5
            );
        }
        let stat = statistics(&[f32::NAN, f32::from_bits(0xffc03456)], 0, 1, 2);
        assert_eq!(stat.finite_count, 0);
        for value in [stat.mean, stat.spread, stat.minimum, stat.maximum] {
            assert_eq!(value.to_bits(), 0x7fc00000);
        }
        assert_eq!(
            paintball(
                &[f32::NAN, f32::NEG_INFINITY],
                0,
                1,
                2,
                0,
                0.0,
                Comparison::Lt
            ),
            0
        );
    }

    #[test]
    fn extreme_finite_inputs_accumulate_in_double_without_overflow() {
        let maximum = f32::MAX;
        let stat = statistics(&[maximum, maximum], 0, 1, 2);
        assert_eq!(stat.mean.to_bits(), maximum.to_bits());
        assert_eq!(stat.spread.to_bits(), 0);
        let stat = statistics(&[maximum, -maximum], 0, 1, 2);
        assert_eq!(stat.mean.to_bits(), 0);
        // The variance is finite in f64. Only its final f32 conversion overflows.
        assert_eq!(stat.spread, f32::INFINITY);
        let tiny = f32::from_bits(1);
        let stat = statistics(&[tiny, tiny], 0, 1, 2);
        assert_eq!(stat.mean.to_bits(), 0);
        assert_eq!(stat.spread.to_bits(), 0);
    }

    #[test]
    fn cuda_ftz_operations_preserve_stored_subnormal_words_and_conversion_signs() {
        let tiny = f32::from_bits(1);
        let values = [tiny, f32::from_bits(2), -tiny, -0.0];
        let stat = statistics(&values, 0, 1, 4);
        assert_eq!(stat.mean.to_bits(), 0);
        assert_eq!(stat.spread.to_bits(), 0);
        assert_eq!(stat.minimum.to_bits(), 1);
        assert_eq!(stat.maximum.to_bits(), 1);
        assert_eq!(stat.finite_count, 4);
        assert_eq!(
            probability(&values, 0, 1, 4, 0.0, Comparison::Lt, true).to_bits(),
            0
        );
        assert!(Comparison::Ge.selected(-tiny, tiny));
        assert!(!Comparison::Gt.selected(tiny, -tiny));
        assert!(Comparison::Le.selected(tiny, -tiny));
        assert!(!Comparison::Lt.selected(-tiny, tiny));
        let minimum_normal = f32::from_bits(0x00800000);
        let maximum_subnormal = f32::from_bits(0x007fffff);
        let stat = statistics(
            &[
                minimum_normal,
                minimum_normal,
                maximum_subnormal,
                maximum_subnormal,
            ],
            0,
            1,
            4,
        );
        assert_eq!(stat.mean.to_bits(), 0);
        assert_eq!(stat.spread.to_bits(), 0);
        assert_eq!(stat.minimum.to_bits(), 0x007fffff);
        assert_eq!(stat.maximum.to_bits(), 0x00800000);
        let negatives = [0x80000001, 0x80000002, 0x80000003, 0x80000004].map(f32::from_bits);
        let stat = statistics(&negatives, 0, 1, 4);
        assert_eq!(stat.mean.to_bits(), 0);
        assert_eq!(stat.spread.to_bits(), 0);
        assert_eq!(stat.minimum.to_bits(), 0x80000001);
        assert_eq!(stat.maximum.to_bits(), 0x80000001);
        assert_eq!(cuda_demote(-f64::from(tiny)).to_bits(), 0x80000000);
        let stat = statistics(&[-minimum_normal, 0.0, 0.0, 0.0], 0, 1, 4);
        assert_eq!(stat.mean.to_bits(), 0x80000000);
        assert_eq!(stat.spread.to_bits(), 0);
    }

    #[test]
    fn strict_extrema_keep_first_signed_zero_and_one_member_spread_is_positive_zero() {
        for values in [[-0.0f32, 0.0], [0.0f32, -0.0]] {
            let stat = statistics(&values, 0, 1, 2);
            assert_eq!(stat.minimum.to_bits(), values[0].to_bits());
            assert_eq!(stat.maximum.to_bits(), values[0].to_bits());
            assert_eq!(stat.mean.to_bits(), 0);
            assert_eq!(stat.spread.to_bits(), 0);
        }
        assert_eq!(statistics(&[-0.0], 0, 1, 1).spread.to_bits(), 0);
    }

    #[test]
    fn probability_relations_and_second_paintball_word_match_the_kernel() {
        let values = [0.0, 1.0, 2.0];
        for (relation, count) in [
            (Comparison::Ge, 2),
            (Comparison::Gt, 1),
            (Comparison::Le, 2),
            (Comparison::Lt, 1),
        ] {
            assert_eq!(
                probability(&values, 0, 1, 3, 1.0, relation, true).to_bits(),
                ((count as f64 / 3.0) as f32).to_bits()
            );
        }
        let mut values = vec![0.0; 67];
        for member in [0, 53, 63, 64, 66] {
            values[member] = 1.0;
        }
        assert_eq!(
            paintball(&values, 0, 1, 67, 0, 0.5, Comparison::Ge),
            1 | (1u64 << 53) | (1u64 << 63)
        );
        assert_eq!(paintball(&values, 0, 1, 67, 1, 0.5, Comparison::Ge), 5);
    }

    #[test]
    fn spaghetti_uses_clockwise_corner_bits_and_255_for_nonfinite_corners() {
        let values = [1.0, 0.0, 0.0, 1.0, f32::NAN, 0.0, 0.0, 1.0];
        assert_eq!(spaghetti(&values, 0, 0, [2, 2], 0.5, Comparison::Ge), 5);
        assert_eq!(spaghetti(&values, 0, 1, [2, 2], 0.5, Comparison::Ge), 255);
        assert_eq!(spaghetti(&[1.0; 4], 0, 0, [2, 2], 1.0, Comparison::Gt), 0);
    }

    #[test]
    fn stored_float_words_do_not_promote_nan_payloads_signed_zero_or_subnormals() {
        let words = [0x80000000, 0x7fa01234, 0x7fc05678, 0x00000001, 0x80000001];
        let mut bytes = Vec::new();
        for word in words {
            f32::from_bits(word).append(&mut bytes);
        }
        assert_eq!(
            bytes,
            words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn request_rejects_duplicate_rosters_fields_thresholds_and_unsafe_names() {
        assert!(validate_request(&request()).is_ok());
        let mut invalid = request();
        invalid.member_order[1] = invalid.member_order[0];
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.fields[0].field = "../temperature2".into();
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.fields.push(request().fields.pop().unwrap());
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.fields[0].threshold_bits = vec![0.0f32.to_bits(), (-0.0f32).to_bits()];
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.fields[0].threshold_bits = vec![f32::INFINITY.to_bits()];
        assert!(validate_request(&invalid).is_err());
        let mut invalid = request();
        invalid.shape = [1, 2];
        assert!(validate_request(&invalid).is_err());
    }

    #[test]
    fn request_does_not_coerce_nonnumeric_member_or_threshold_metadata() {
        let mut value = serde_json::to_value(serde_json::json!({
            "schema": REQUEST_SCHEMA, "member_order": ["9", 3], "shape": [2, 2], "valid_time": "hour", "packs": [], "fields": []
        })).unwrap();
        assert!(serde_json::from_value::<Request>(value.clone()).is_err());
        value["member_order"] = serde_json::json!([9, 3]);
        value["valid_time"] = serde_json::json!(5);
        assert!(serde_json::from_value::<Request>(value).is_err());
    }

    #[test]
    fn typed_packs_restore_sparse_global_member_order_and_emit_verified_raw_buffers() {
        let mut fixture = Fixture::new();
        let high_member = (1u64 << 60) + 3;
        let first_words = [0x80000000u32, 0x7fa01234, 0x00000001, 0x3f800000];
        let second_words = [0x00000000u32, 0x3f800000, 0x80000001, 0x40000000];
        let first = first_words.map(f32::from_bits);
        let second = second_words.map(f32::from_bits);
        let second_path = fixture.pack("second.nc", &[high_member], &second, false, false);
        let first_path = fixture.pack("first.nc", &[9], &first, false, false);
        let mut request = request();
        request.member_order = vec![9, high_member];
        request.packs = vec![
            PackRequest {
                path: second_path,
                member_ids: vec![high_member],
            },
            PackRequest {
                path: first_path,
                member_ids: vec![9],
            },
        ];
        let packs = load_packs(&request).unwrap();
        let values = member_values(&packs, "temperature2", 2, 4).unwrap();
        let wanted: Vec<_> = first_words.into_iter().chain(second_words).collect();
        assert_eq!(
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            wanted
        );
        drop(packs);
        let output = fixture.root.join("buffers");
        let receipt = reduce(&request, &output).unwrap();
        fixture.outputs(output.clone(), &receipt);
        let kinds: Vec<_> = receipt
            .buffers
            .iter()
            .map(|buffer| buffer.name.as_str())
            .collect();
        assert_eq!(
            kinds,
            [
                "temperature2:mean",
                "temperature2:spread",
                "temperature2:min",
                "temperature2:max",
                "temperature2:finite_count",
                "temperature2:thresholds",
                "temperature2:probability",
                "temperature2:paintball",
                "temperature2:spaghetti",
                "temperature2:members"
            ]
        );
        for buffer in &receipt.buffers {
            assert!(buffer.path.is_absolute());
            let bytes = fs::read(&buffer.path).unwrap();
            assert_eq!(bytes.len(), buffer.bytes);
            assert_eq!(format!("{:x}", Sha256::digest(&bytes)), buffer.sha256);
        }
        let words = |kind: &str| -> Vec<u32> {
            let buffer = receipt
                .buffers
                .iter()
                .find(|buffer| buffer.name.ends_with(kind))
                .unwrap();
            fs::read(&buffer.path)
                .unwrap()
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect()
        };
        assert_eq!(words(":members"), wanted);
        assert_eq!(words(":mean"), [0, 0x7fc00000, 0, 1.5f32.to_bits()]);
        assert_eq!(words(":min")[0], 0x80000000);
        assert_eq!(words(":max")[0], 0x80000000);
        assert_eq!(words(":finite_count"), [2, 1, 2, 2]);
        assert_eq!(words(":probability"), [0, 0x7fc00000, 0, 1.0f32.to_bits()]);
        assert!(reduce(&request, &output)
            .unwrap_err()
            .contains("create new reducer output directory"));
    }

    #[test]
    fn typed_pack_validation_rejects_duplicate_incomplete_mismatched_or_promoted_inputs() {
        let mut fixture = Fixture::new();
        let good = fixture.pack("good.nc", &[9, 3], &[1.0; 8], false, false);
        let numeric = fixture.pack("numeric.nc", &[9, 3], &[1.0; 8], true, false);
        let double = fixture.pack("double.nc", &[9, 3], &[1.0; 8], false, true);
        let mut request = request();
        request.packs = vec![PackRequest {
            path: good.clone(),
            member_ids: vec![9, 3],
        }];
        assert!(load_packs(&request).is_ok());
        request.packs.push(PackRequest {
            path: good.clone(),
            member_ids: vec![9, 3],
        });
        assert!(load_packs(&request)
            .err()
            .unwrap()
            .contains("occurs in more than one pack slot"));
        request.packs = vec![PackRequest {
            path: good,
            member_ids: vec![3, 9],
        }];
        assert!(load_packs(&request)
            .err()
            .unwrap()
            .contains("stored member_ids differ"));
        request.packs = vec![PackRequest {
            path: numeric,
            member_ids: vec![9, 3],
        }];
        assert!(load_packs(&request)
            .err()
            .unwrap()
            .contains("missing string attribute valid_time"));
        request.packs = vec![PackRequest {
            path: double,
            member_ids: vec![9, 3],
        }];
        assert!(load_packs(&request).err().unwrap().contains("expected F32"));
        let partial = fixture.pack("partial.nc", &[9], &[1.0; 4], false, false);
        request.packs = vec![PackRequest {
            path: partial,
            member_ids: vec![9],
        }];
        assert!(load_packs(&request)
            .err()
            .unwrap()
            .contains("do not cover the complete"));
    }
}
