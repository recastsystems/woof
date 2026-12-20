//! RUC depth-node initialization, WRF v4.6.1 module_soil_pre.F,
//! init_soil_depth_3 and init_soil_3_real. No four-to-nine padding.
use crate::error::{MpasError, MpasResult};
pub const DEPTHS: [f32; 9] = [0., 0.01, 0.04, 0.10, 0.30, 0.60, 1., 1.60, 3.];
pub fn thicknesses() -> Vec<f32> {
    let mut edges = [0.; 9];
    let mut dz = vec![0.; 9];
    edges[1] = (DEPTHS[1] + DEPTHS[0]) * 0.5;
    dz[0] = edges[1];
    for k in 1..8 {
        edges[k] = (DEPTHS[k+1] + DEPTHS[k]) * 0.5;
        dz[k] = edges[k] - edges[k-1];
    }
    dz[8] = DEPTHS[8] - edges[7];
    dz
}
pub fn remap(depths: &[f32], samples: &[f32]) -> MpasResult<Vec<f32>> {
    if depths.len() != samples.len() || depths.len() < 2
        || depths.windows(2).any(|w| w[0] >= w[1])
        || depths.iter().chain(samples).any(|x| !x.is_finite()) {
        return Err(MpasError::Refusal("RUC requires finite samples on increasing source depths".into()));
    }
    DEPTHS.iter().map(|&z| {
        let k = depths.windows(2).position(|w| w[0] <= z && z <= w[1])
            .ok_or_else(|| MpasError::Refusal(format!("RUC depth {z} m has no source bracket")))?;
        Ok((samples[k] * (depths[k+1]-z) + samples[k+1] * (z-depths[k]))
            / (depths[k+1]-depths[k]))
    }).collect()
}
/// The deep anchor of a layer source's column, centimetres: WRF's 300 cm,
/// where the deep (annual mean) temperature stands.
pub const DEEP_ANCHOR_CM: f32 = 300.0;
/// A layer source's sample depths, centimetres, from its layer thicknesses:
/// WRF's integer mid-depth (char2int2), or the exact mid-depth where the
/// integer one would not lie below the depth above it (the 0 cm skin anchor
/// for the first layer). ICON's 0-1 cm TERRA layer has integer mid-depth 0,
/// on the skin anchor, so its samples did not increase and every land column
/// was refused ("RUC requires finite samples on increasing source depths");
/// it samples at 0.5 cm. Every other layer source keeps WRF's depths: GFS 5,
/// 25, 70, 150; IFS and ERA5 3, 17, 64, 194.
pub fn layer_mid_depths_cm(dzs_cm: &[f32]) -> Vec<f32> {
    let mut mids: Vec<f32> = Vec::with_capacity(dzs_cm.len());
    let mut top = 0i64;
    for &dz in dzs_cm {
        let bottom = top + dz.round() as i64;
        let whole = ((top + bottom) / 2) as f32;
        let above = mids.last().copied().unwrap_or(0.0);
        mids.push(if whole > above { whole } else { (top + bottom) as f32 * 0.5 });
        top = bottom;
    }
    mids
}
/// One land column from a layer source (WPS `FLAG_SOIL_LAYERS`, e.g. GFS or
/// ERA5), as WRF v4.6.1 `init_soil_3_real` builds its samples before the
/// interpolation: temperature is anchored at 0 m by the skin temperature and
/// at 3 m by the deep temperature; moisture at 0 m by a linear extrapolation
/// off the top two layers (in WRF's own expression order, dividing by the
/// difference of the integer centimetre mid-depths) and at 3 m by repeating
/// the deepest layer. `mid_cm` are the layer mid-depths in centimetres.
///
/// The deep anchor stands for everything at and below it: a source layer
/// whose mid-depth is at or below 3 m (ICON's 243-729 cm and 729-2187 cm
/// TERRA layers) is not a sample, because the column's samples must increase
/// to the 3 m anchor. Temperature there is the deep temperature; moisture is
/// the deepest layer above it, repeated, as for every source. No source whose
/// layers all lie above 3 m changes: GFS (5, 25, 70, 150 cm), IFS and ERA5
/// (3, 17, 64, 194 cm: their 100-289 cm layer lies above the anchor).
pub fn layer_column(mid_cm: &[f32], st: &[f32], sm: &[f32], tsk: f32, tmn: f32)
    -> MpasResult<(Vec<f32>, Vec<f32>)> {
    if mid_cm.len() < 2 || st.len() != mid_cm.len() || sm.len() != mid_cm.len() {
        return Err(MpasError::Refusal("RUC layer source needs at least two layers with temperature and moisture".into()));
    }
    let above = mid_cm.iter().take_while(|&&z| z < DEEP_ANCHOR_CM).count();
    if above < 2 {
        return Err(MpasError::Refusal(format!(
            "RUC layer source needs at least two layers above the {DEEP_ANCHOR_CM} cm deep anchor; its mid-depths are {mid_cm:?} cm")));
    }
    let (mid_cm, st, sm) = (&mid_cm[..above], &st[..above], &sm[..above]);
    let mut depths = Vec::with_capacity(mid_cm.len() + 2);
    depths.push(0.0f32);
    depths.extend(mid_cm.iter().map(|z| z / 100.0f32));
    depths.push(DEEP_ANCHOR_CM / 100.0f32);
    let mut t = Vec::with_capacity(depths.len());
    t.push(tsk); t.extend_from_slice(st); t.push(tmn);
    let span = mid_cm[1] - mid_cm[0];
    let surface = (sm[0] - sm[1]) / span * mid_cm[0] + sm[0];
    let mut m = Vec::with_capacity(depths.len());
    m.push(surface); m.extend_from_slice(sm); m.push(sm[sm.len() - 1]);
    Ok((remap(&depths, &t)?, remap(&depths, &m)?))
}

/// real.exe's dry floor for RUC from a layer source (WRF v4.6.1
/// `dyn_em/module_initialize_real.F:3435-3446`, `account_for_zero_soil_moisture`,
/// `CASE (RUCLSMSCHEME)`, `flag_soil_layers` arm): `SMOIS = MAX(SMOIS, 0.005)`
/// on every level.  The linear surface anchor [`layer_column`] builds off a
/// dry top layer goes negative (desert cells), and the 0 and 1 cm nodes with
/// it; real.exe never hands RUC that column.  A node source gets no floor
/// (the `flag_soil_levels` arm is a no-op).  Returns how many values were
/// raised and the smallest value before the floor.
pub const LAYER_MOISTURE_FLOOR: f32 = 0.005;
pub fn floor_layer_moisture(smois: &mut [f32]) -> (usize, f32) {
    let mut raised = 0;
    let mut lowest = f32::INFINITY;
    for value in smois.iter_mut() {
        if *value < LAYER_MOISTURE_FLOOR {
            raised += 1;
            lowest = lowest.min(*value);
            *value = LAYER_MOISTURE_FLOOR;
        }
    }
    (raised, lowest)
}

/// One land column from a node source (WPS `FLAG_SOIL_LEVELS`, e.g. HRRR,
/// RAP or RRFS): the nodes are the samples, with no anchors.
pub fn node_column(depth_cm: &[f32], st: &[f32], sm: &[f32]) -> MpasResult<(Vec<f32>, Vec<f32>)> {
    let depths: Vec<f32> = depth_cm.iter().map(|z| z / 100.0f32).collect();
    Ok((remap(&depths, st)?, remap(&depths, sm)?))
}

#[cfg(test)] mod tests {
    use super::*;
    /// Every oracle land column WRF's default path produces (flag_sm_adj = 0
    /// for layers; nodes ignore the flag) must be reproduced bit for bit by
    /// the column builders the init uses. The adjusted and reversed-order
    /// layer experiments are WRF behaviours this init does not select.
    #[test] fn every_default_wrf_oracle_land_column_is_bit_identical() {
        let csv=include_str!("../../../../../../woof/data/ruc/oracle/soil_ingest.csv");
        let mut lines=csv.lines().filter(|line| !line.starts_with('#') && !line.is_empty());
        let names:Vec<_>=lines.next().unwrap().trim_start_matches('\u{feff}').split(',').collect();
        let (mut layers, mut nodes) = (0, 0);
        for line in lines {
            let row:Vec<_>=line.split(',').collect();
            let get=|name:&str| row[names.iter().position(|n|*n==name).unwrap()];
            let num=|name:&str| get(name).trim().parse::<f32>().unwrap();
            if num("landmask") != 1. { continue; }
            let n: usize = get("nlev").parse().unwrap();
            let read=|prefix:&str, count:usize| (1..=count).map(|k|num(&format!("{prefix}_{k}"))).collect::<Vec<_>>();
            let (t, m) = if get("flag_soil_layers") == "1" {
                if get("flag_sm_adj") != "0" { continue; }
                layers += 1;
                layer_column(&read("lev_cm", n), &read("st_src", n), &read("sm_src", n), num("tsk_in"), num("tmn")).unwrap()
            } else {
                nodes += 1;
                node_column(&read("lev_cm", n), &read("st_src", n), &read("sm_src", n)).unwrap()
            };
            for (name, got) in [("tslb", t), ("smois", m)] {
                for (k,(a,b)) in got.into_iter().zip(read(name, 9)).enumerate() {
                    assert_eq!(a.to_bits(),b.to_bits(),"{} {name} level {}: {a} vs WRF {b}",get("experiment"),k+1);
                }
            }
        }
        assert!(layers >= 30 && nodes >= 30, "oracle coverage fell: {layers} layer and {nodes} node columns");
    }
    #[test] fn node_identity_and_layer_interpolation() {
        let samples = [281., 282., 283., 284., 285., 286., 287., 288., 289.];
        assert_eq!(remap(&DEPTHS, &samples).unwrap(), samples);
        let out = remap(&[0., 0.05, 0.25, 0.70, 1.50, 3.], &[280.,281.,285.,294.,310.,340.]).unwrap();
        for (z, value) in DEPTHS.iter().zip(out) { assert!((value-(280.+20.*z)).abs() < 0.0001); }
    }
    /// The 2025-05-19 GFS desert column shape: a dry 0-10 cm layer over a
    /// moister 10-40 cm one extrapolates a negative 0 m anchor, so the 0 and
    /// 1 cm RUC nodes came out negative and the forecast stopped at hour 1.
    /// After real.exe's floor every node is at least 0.005, the nodes below
    /// the anchor's reach are untouched, and the floor is a no-op on a
    /// column that never went below it.
    #[test] fn layer_floor_lifts_the_negative_desert_anchor_only() {
        let (t, mut m) = layer_column(&[5., 25., 70., 150.], &[300., 299., 297., 293.],
            &[0.01, 0.10, 0.12, 0.13], 310., 290.).unwrap();
        assert!(m[0] < 0. && m[1] < 0., "the WRF anchor must go negative here: {m:?}");
        let before = m.clone();
        let (raised, lowest) = floor_layer_moisture(&mut m);
        assert_eq!(raised, 2);
        assert_eq!(lowest, before[0]);
        assert_eq!(&m[..2], &[LAYER_MOISTURE_FLOOR; 2]);
        assert_eq!(&m[2..], &before[2..]);
        assert_eq!(t.len(), 9);
        let (_, mut wet) = layer_column(&[5., 25., 70., 150.], &[300.; 4],
            &[0.30, 0.28, 0.27, 0.26], 300., 290.).unwrap();
        let wet_before = wet.clone();
        assert_eq!(floor_layer_moisture(&mut wet).0, 0);
        assert_eq!(wet, wet_before);
    }
    /// ICON's eight TERRA layers (1, 2, 6, 18, 54, 162, 486, 1458 cm): the
    /// 0-1 cm layer samples at 0.5 cm, the two layers whose mid-depths lie
    /// below the 3 m deep anchor are not samples, and the column builds; the
    /// temperature at 3 m is the deep temperature and the moisture the
    /// 81-243 cm layer's. GFS, IFS and ERA5 depths are WRF's own, unchanged.
    #[test] fn icon_terra_layers_build_a_ruc_column() {
        let mids = layer_mid_depths_cm(&[1., 2., 6., 18., 54., 162., 486., 1458.]);
        assert_eq!(mids, vec![0.5, 2., 6., 18., 54., 162., 486., 1458.]);
        let st = [285., 284.5, 284., 283., 282., 281., 280., 279.];
        let sm = [0.30, 0.29, 0.28, 0.27, 0.26, 0.25, 0.24, 0.23];
        let (t, m) = layer_column(&mids, &st, &sm, 286., 283.).unwrap();
        assert_eq!((t.len(), m.len()), (9, 9));
        assert!(t.iter().chain(&m).all(|x| x.is_finite()));
        assert!((t[0] - 286.).abs() < 1e-3 && (t[8] - 283.).abs() < 1e-3, "{t:?}");
        assert!((m[8] - 0.25).abs() < 1e-6, "{m:?}");
        assert_eq!(layer_mid_depths_cm(&[10., 30., 60., 100.]), vec![5., 25., 70., 150.]);
        assert_eq!(layer_mid_depths_cm(&[7., 21., 72., 189.]), vec![3., 17., 64., 194.]);
        assert!(layer_column(&[350., 400.], &[280., 279.], &[0.2, 0.2], 281., 280.).is_err());
    }
    #[test] fn refuses_missing_deep_source_and_nan() {
        assert!(remap(&[0.,1.], &[280.,290.]).is_err());
        assert!(remap(&[0.,3.], &[f32::NAN,290.]).is_err());
        assert_eq!(thicknesses(), vec![0.005,0.024999999,0.045,0.13,0.25,0.35,0.49999994,1.,0.70000005]);
    }
    #[test] fn source_node_columns_match_the_retained_wrf_soil_oracle() {
        let csv=include_str!("../../../../../../woof/data/ruc/oracle/soil_ingest.csv");
        let mut lines=csv.lines().filter(|line| !line.starts_with('#') && !line.is_empty());
        let names:Vec<_>=lines.next().unwrap().trim_start_matches('\u{feff}').split(',').collect();
        let mut checked=0;
        for line in lines {
            let row:Vec<_>=line.split(',').collect();
            let get=|name:&str| row[names.iter().position(|n|*n==name).unwrap()];
            if get("flag_soil_levels")!="1" || get("nlev")!="9" || get("landmask").parse::<f32>().unwrap()!=1. {continue;}
            let read=|prefix:&str| (1..=9).map(|k|get(&format!("{prefix}_{k}")).parse::<f32>().unwrap()).collect::<Vec<_>>();
            let depths:Vec<f32>=read("lev_cm").into_iter().map(|z|z/100.).collect();
            for (source,target) in [("st_src","tslb"),("sm_src","smois")] {
                let got=remap(&depths,&read(source)).unwrap();
                for (k,(a,b)) in got.into_iter().zip(read(target)).enumerate() {
                    assert_eq!(a.to_bits(),b.to_bits(),"{} {source} level {}",get("experiment"),k+1);
                }
            }
            checked+=1;
        }
        assert!(checked>=4,"the WRF oracle must exercise multiple source node columns");
    }
}
