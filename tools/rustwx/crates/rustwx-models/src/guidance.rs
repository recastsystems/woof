//! Post-processed guidance fields a product reads beside a run's own output
//! (`data/guidance-fields.json`), one row each.  The row names the model, its
//! products per domain, the exact index selector and the record's GRIB2
//! identity; the URL comes from this crate's own builders, so a guidance field
//! is data over the shared fetch path, not a new fetcher.
use serde::{Deserialize, Serialize};

const TABLE: &str = include_str!("../data/guidance-fields.json");
pub const SCHEMA: &str = "rustwx.guidance-fields.v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuidanceDomain {
    /// The file-name domain token (`co`, `ak`).
    pub token: String,
    /// The rustwx-models product (`core/co`).
    pub product: String,
    /// The plain name a map prints (`CONUS`).
    pub label: String,
    /// A generous box around the domain's grid (west, south, east, north in
    /// degrees; east may pass 180), so a run far outside is refused without
    /// a fetch.  The regrid, not the box, decides real coverage.
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grib2Identity {
    pub discipline: u8,
    pub category: u8,
    pub parameter: u8,
    pub product_template: u16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuidanceField {
    pub name: String,
    pub title: String,
    pub model: String,
    pub source: String,
    pub domains: Vec<GuidanceDomain>,
    pub var_pattern: String,
    pub exclude_forecast_contains: Vec<String>,
    pub grib2: Grib2Identity,
    pub units: String,
    pub valid_range: [f32; 2],
    /// Which leads of a cycle carry the record (`steps` in the table).
    pub steps: StepSchedule,
    pub cycle_lookback_hours: u32,
    pub licence: String,
    pub notes: String,
}

/// The published steps of a cycle.  Every lead to `hourly_through_lead`;
/// after it, the leads whose valid time is a whole multiple of a run's
/// `every_hours` (UTC), each run lasting while the valid time is at most
/// `through_hours` past the last `synoptic_hours` hour at or before the cycle
/// (00/06/12/18Z for 6).  NBM's 01Z cycle so steps f050, f053 ... f191, then
/// f197 ... f263; its 00Z cycle f051 ... f192, then f198 ... f264.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepSchedule {
    pub hourly_through_lead: u32,
    pub synoptic_hours: u32,
    pub aligned: Vec<AlignedSteps>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AlignedSteps {
    pub every_hours: u32,
    pub through_hours: u32,
}

#[derive(Deserialize)]
struct Table {
    schema: String,
    rows: Vec<GuidanceField>,
}

/// Every row of the table.  The table ships inside the binary, so a parse
/// failure is a build defect and panics in the test below, never at a user.
pub fn guidance_fields() -> Vec<GuidanceField> {
    let table: Table = serde_json::from_str(TABLE).expect("guidance-fields.json parses");
    assert_eq!(table.schema, SCHEMA, "guidance-fields.json schema");
    table.rows
}

pub fn guidance_field(name: &str) -> Option<GuidanceField> {
    guidance_fields().into_iter().find(|row| row.name == name)
}

impl GuidanceField {
    /// Every published lead of a cycle starting at `cycle_hour` (UTC),
    /// ascending.
    pub fn leads(&self, cycle_hour: u32) -> Vec<u32> {
        let s = &self.steps;
        let offset = if s.synoptic_hours == 0 { 0 } else { cycle_hour % s.synoptic_hours };
        let mut leads: Vec<u32> = (1..=s.hourly_through_lead).collect();
        let end = s.aligned.iter().map(|run| run.through_hours).max().unwrap_or(0);
        for lead in s.hourly_through_lead + 1..=end.saturating_sub(offset) {
            let since = offset + lead;
            if let Some(run) = s.aligned.iter().find(|run| since <= run.through_hours) {
                if run.every_hours > 0 && (cycle_hour + lead) % run.every_hours == 0 {
                    leads.push(lead);
                }
            }
        }
        leads
    }

    /// The lead of the guidance step whose period holds a time
    /// `seconds_after_cycle` past a cycle starting at `cycle_hour`: the first
    /// published lead at or after it (at 00Z an hourly interval ending at
    /// f049 takes the f051 step, which covers f048-f051; at 02Z it takes
    /// f049).  `None` past the last lead or at or before the cycle.
    pub fn period_lead(&self, cycle_hour: u32, seconds_after_cycle: i64) -> Option<u32> {
        if seconds_after_cycle <= 0 {
            return None;
        }
        let hours = u32::try_from((seconds_after_cycle + 3599) / 3600).ok()?;
        self.leads(cycle_hour).into_iter().find(|&lead| lead >= hours)
    }

    pub fn last_lead(&self, cycle_hour: u32) -> Option<u32> {
        self.leads(cycle_hour).last().copied()
    }

    pub fn domain(&self, token: &str) -> Option<&GuidanceDomain> {
        self.domains.iter().find(|domain| domain.token == token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_parses_and_names_nbm_snow_ratio() {
        let row = guidance_field("nbm_snow_liquid_ratio").unwrap();
        assert_eq!(row.model, "nbm");
        assert_eq!(row.var_pattern, "SNOWLR:surface");
        assert_eq!(row.exclude_forecast_contains, ["% level"]);
        assert_eq!(
            row.domains.iter().map(|d| d.product.as_str()).collect::<Vec<_>>(),
            ["core/co", "core/ak"]
        );
        // Every product is one rustwx-models already builds URLs for.
        for domain in &row.domains {
            let cycle = rustwx_core::CycleSpec::new("20261123", 0).unwrap();
            let request = crate::ModelRunRequest::new(
                rustwx_core::ModelId::Nbm,
                cycle,
                24,
                domain.product.clone(),
            )
            .unwrap();
            let url = crate::build_grib_url(rustwx_core::SourceId::Aws, &request).unwrap();
            assert!(
                url.ends_with(&format!("blend.t00z.core.f024.{}.grib2", domain.token)),
                "{url}"
            );
        }
    }

    #[test]
    fn period_lead_follows_the_published_schedule() {
        let row = guidance_field("nbm_snow_liquid_ratio").unwrap();
        let h = |hours: f64| (hours * 3600.0) as i64;
        assert_eq!(row.period_lead(0, 0), None);
        assert_eq!(row.period_lead(0, h(0.25)), Some(1));
        assert_eq!(row.period_lead(0, h(1.0)), Some(1));
        assert_eq!(row.period_lead(0, h(48.0)), Some(48));
        assert_eq!(row.period_lead(0, h(49.0)), Some(51));
        assert_eq!(row.period_lead(0, h(88.0)), Some(90));
        assert_eq!(row.period_lead(0, h(91.0)), Some(93));
        assert_eq!(row.period_lead(0, h(193.0)), Some(198));
        assert_eq!(row.period_lead(0, h(264.0)), Some(264));
        assert_eq!(row.period_lead(0, h(265.0)), None);
        // The 02Z cycle that failed: f102 is not published, f100 and f103 are.
        assert_eq!(row.period_lead(2, h(101.0)), Some(103));
        assert_eq!(row.period_lead(2, h(49.0)), Some(49));
        assert_eq!(row.period_lead(1, h(49.0)), Some(50));
        assert_eq!(row.period_lead(3, h(49.0)), Some(51));
        assert_eq!(row.last_lead(0), Some(264));
        assert_eq!(row.last_lead(1), Some(263));
        assert_eq!(row.last_lead(3), Some(261));
        assert_eq!(row.last_lead(5), Some(259));
    }

    /// The schedule against the SNOWLR records NBM published for every cycle
    /// of 23 Nov 2026 (read from each lead's .idx): 108 steps at 00/01/02Z
    /// and the same hours +6/+12/+18, 107 at 03/04/05Z and theirs; the long
    /// end of each listed here as published.
    #[test]
    fn the_schedule_matches_every_published_cycle() {
        let row = guidance_field("nbm_snow_liquid_ratio").unwrap();
        for hour in 0..24u32 {
            let leads = row.leads(hour);
            assert_eq!(leads.len(), if hour % 6 < 3 { 108 } else { 107 }, "{hour}Z");
            assert!(leads.windows(2).all(|w| w[0] < w[1]));
        }
        let tail = |hour: u32| row.leads(hour).into_iter().filter(|&l| l > 186).collect::<Vec<_>>();
        assert_eq!(tail(0), [189, 192, 198, 204, 210, 216, 222, 228, 234, 240, 246, 252, 258, 264]);
        assert_eq!(tail(1), [188, 191, 197, 203, 209, 215, 221, 227, 233, 239, 245, 251, 257, 263]);
        assert_eq!(tail(3), [189, 195, 201, 207, 213, 219, 225, 231, 237, 243, 249, 255, 261]);
        assert_eq!(tail(5), [187, 193, 199, 205, 211, 217, 223, 229, 235, 241, 247, 253, 259]);
        let after48 = |hour: u32| row.leads(hour).into_iter().filter(|&l| l > 48).take(3).collect::<Vec<_>>();
        assert_eq!(after48(0), [51, 54, 57]);
        assert_eq!(after48(1), [50, 53, 56]);
        assert_eq!(after48(2), [49, 52, 55]);
        assert_eq!(after48(3), [51, 54, 57]);
    }
}
