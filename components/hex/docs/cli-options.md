# Command options

Use the command name followed by `--help` for arguments, choices and examples.
This index lists parser spellings, including compatibility flags. Some combinations require
a specific source or mesh. See [zoom ensembles](zoom-ensemble.md) and [zoom rosters](zoom-roster.md).

## `woof hex`

`--backend` `--version`

## `woof hex add-nest`

`--cadence-hours` `--cadence-minutes` `--card-ledger` `--card-queue` `--card-reservation`
`--device` `--dx-km` `--firing-json` `--forecast-dir` `--geog`
`--hours` `--icechunk-store` `--init` `--lane-prefix` `--lat`
`--lon` `--mesh` `--name` `--nest-vram-mib` `--numerics`
`--out` `--output-config` `--output-format` `--parent-hours` `--physics-profile`
`--queue-wait-seconds` `--render-products` `--simulation-start` `--size-km` `--start`
`--stop-after-cents` `--usd-per-hour` `--wait-for-nest` `--wait-minutes` `--watch`
`--watch-timeout-minutes`

## `woof hex adjoint-test`

`--ad-backend` `--ad-grad-prec` `--ad-preset` `--amplitude` `--assets`
`--at` `--boundary-layer` `--box` `--branch-judge` `--card`
`--cards` `--case` `--check-all` `--check-precision` `--chunk-cols`
`--circle` `--cloud-derivative` `--compiled-card-mib` `--compiled-dycore-kernels` `--compiled-model`
`--compiled-start` `--compiled-tempo` `--compiled-tempo-smooth` `--cumulus` `--directions`
`--dot-bar` `--dot-directions` `--dot-fields` `--dot-redraw` `--dt`
`--dycore-levels` `--dycore-only` `--gfs-start` `--gradient-mesh` `--gradient-plan`
`--grid` `--hrrrv5-rules` `--init` `--inner-model` `--inner-model-keep`
`--inner-physics` `--inner-physics-keep` `--keep-gradient` `--level` `--level-width`
`--levels` `--livetape-capture` `--livetape-fields` `--livetape-max-columns` `--livetape-plan`
`--mesh` `--metric` `--need-host-mib` `--need-mib` `--no-self-dot`
`--numerics` `--oro` `--out` `--physics-mode` `--plan`
`--plant-error` `--proof` `--radiation-seed` `--radius-km` `--rank-plans`
`--record-ranks` `--record-route` `--reverse` `--reverse-precision` `--row`
`--runner` `--seed` `--spill-dir` `--steps` `--suite`
`--taylor` `--tempo-image` `--wait-card`

## `woof hex ask`

`--at` `--box` `--budget-min` `--card-class` `--card-runner`
`--cycle` `--dry-run` `--follow-ups` `--full-check` `--json`
`--kind` `--lead-h` `--measure` `--numerics` `--other-sources`
`--plan-only` `--products` `--radius-km` `--session` `--source`
`--template`

## `woof hex bench`

`--numerics`

## `woof hex bench report`

`--dt` `--hours` `--json` `--statistic`

## `woof hex chem-sources`

`--numerics`

## `woof hex chem-sources fetch`

`--output` `--research-license` `--source` `--table` `--valid-time`

## `woof hex chem-sources list`

`--table`

## `woof hex chem-sources prepare`

`--humidity-input` `--input` `--map-bounds` `--map-output` `--map-spacing-deg`
`--max-distance-m` `--mesh` `--output` `--pressure-file` `--pressure-variables`
`--research-license` `--source` `--species` `--table` `--threads`
`--time-index` `--valid-time`

## `woof hex country`

`--background-fit` `--background-km` `--boundary-cycle` `--boundary-interval-hours` `--boundary-recipe`
`--boundary-source` `--boundary-stream` `--brand` `--cycle` `--deep-soil-temperature`
`--devices` `--earth2-input` `--ellipse` `--endpoint-workers` `--fine-dx-m`
`--forecast-arg` `--geog` `--geometry` `--gpuwm-checkout` `--grid`
`--history-every-minutes` `--hours` `--icechunk-store` `--init` `--lead-hours`
`--member` `--model-label` `--numerics` `--observation-config` `--output-config`
`--output-format` `--point` `--polygon` `--radius-km` `--ramp-onset`
`--region` `--row` `--samehost-column-cost-model` `--samehost-column-costs` `--samehost-devices`
`--samehost-layouts` `--samehost-part` `--samehost-partition` `--samehost-ranks` `--shape`
`--skip` `--source` `--source-table` `--stage` `--staged`
`--static` `--table` `--view-label` `--work-dir`

## `woof hex cull`

`--clobber` `--engine` `--name` `--numerics` `--out-dir`
`--parent-grid` `--parent-init` `--parent-static` `--receipt` `--region`

## `woof hex cycle`

`--numerics`

## `woof hex cycle plan`

`--class-id` `--coarse-history` `--coarse-parent-grid` `--cycle-hours` `--cycles`
`--dt` `--fine-hours` `--forecast-arg` `--gpuwm-checkout` `--history-every-minutes`
`--lbc-exe` `--lbc-interval-seconds` `--max-slots` `--mesh-exe` `--metrics`
`--no-delayed-start` `--no-render` `--nominal-dx-m` `--out` `--parent-grid`
`--parent-history` `--parent-init` `--parent-row` `--parent-static` `--plan-window-hours`
`--policy` `--repo` `--state`

## `woof hex cycle run`

`--class-id` `--coarse-history` `--coarse-parent-grid` `--cycle-hours` `--cycles`
`--dt` `--fine-hours` `--forecast-arg` `--gpuwm-checkout` `--history-every-minutes`
`--lbc-exe` `--lbc-interval-seconds` `--max-slots` `--mesh-exe` `--metrics`
`--no-delayed-start` `--no-render` `--nominal-dx-m` `--out` `--parent-grid`
`--parent-history` `--parent-init` `--parent-row` `--parent-static` `--plan-window-hours`
`--policy` `--repo` `--state`

## `woof hex doctor`

`--explain` `--json` `--numerics`

## `woof hex ensemble`

`--analysis` `--cycle-hours` `--deadline-seconds` `--discard-history` `--discard-inputs`
`--export-dir` `--export-hours` `--extract-grid-deg` `--extract-levels` `--forecast-only`
`--gpuwm-checkout` `--history-every-minutes` `--icechunk-store` `--io-workers` `--manifest`
`--member-root` `--member-seconds-estimate` `--members` `--members-per-card` `--numerics`
`--out` `--output-config` `--output-format` `--prepare-ahead` `--recenter-humidity`
`--resolution-km` `--sample-seconds`

## `woof hex ensemble-prepare`

`--grid` `--jobs` `--lagged` `--members` `--mesh`
`--mesh-rows` `--met-engine` `--numerics` `--out` `--resolution-km`
`--source` `--source-cycle` `--source-hour` `--static` `--table`
`--vertical-spec` `--vtable`

## `woof hex examples`

`--copy` `--force` `--numerics`

## `woof hex export`

`--convert-exe` `--field-set` `--follow` `--follow-every-minutes` `--follow-frames`
`--follow-from` `--follow-poll-seconds` `--follow-timeout-minutes` `--history` `--init`
`--jobs` `--keep-scratch` `--mesh` `--model-label` `--nc-format`
`--numerics` `--out` `--overwrite` `--remap` `--scratch`
`--simulation-start` `--view` `--window`

## `woof hex fetch-assets`

`--cache` `--from` `--json` `--list` `--numerics`
`--only`

## `woof hex forecast`

`--acoustic-substeps` `--analysis` `--analysis-work` `--background-hours` `--balance-series`
`--boundary-fingerprint-every` `--brand` `--cam-coefficient` `--cam-damping-levels` `--case-label`
`--checkpoint-hours` `--chemistry-config` `--convection` `--coupled-ocean-books` `--coupled-ocean-cache-dir`
`--coupled-ocean-device` `--coupled-ocean-grid` `--coupled-ocean-init` `--coupled-ocean-sea-ice` `--coupled-ocean-seconds`
`--coupled-ocean-sst-match` `--coupled-ocean-start-currents` `--coupled-ocean-subcells` `--da-analysis` `--damping-start-m`
`--device-bytes-per-cell` `--device-fixed-mib` `--devices` `--dt` `--dynamics`
`--fingerprint-every` `--fullstep-local-timestep` `--fullstep-lts-buffer-rings` `--fullstep-lts-max-rate` `--fullstep-lts-mode`
`--gpuwm-checkout` `--grid` `--headroom-mib` `--history-codec` `--history-every-minutes`
`--history-field` `--history-from-minutes` `--horiz-mixing` `--hosts` `--hours`
`--iau` `--iau-analysis` `--iau-increment` `--iau-route` `--iau-window-seconds`
`--ice-owner` `--icechunk-store` `--init` `--init-source` `--invariant`
`--jedi-background` `--jedi-soil-levels` `--lbc-dir` `--licence-opt-in` `--local-timestep`
`--local-timestep-buffer-rings` `--local-timestep-classing` `--local-timestep-rates` `--max-wind` `--member-buffers`
`--members` `--memory-margin` `--mesh` `--model-label` `--monotonic`
`--mpas-source` `--native-physics-library` `--native-physics-tables` `--native-pool-reader` `--nest-triggers`
`--ngw` `--no-card` `--no-coupled-ocean-sst-match` `--no-fullstep-local-timestep` `--no-invariant`
`--no-monotonic` `--no-products` `--no-products-detached` `--no-skeb` `--no-sppt`
`--no-store` `--numerics` `--ocean-mode` `--orographic-statistics` `--out`
`--output-config` `--output-format` `--pbl-cadence` `--physics` `--physics-backend`
`--physics-correct-skip` `--physics-default-backend` `--physics-mode` `--physics-namelist` `--physics-pin-set`
`--physics-profile` `--physics-resources` `--physics-suite` `--preflight` `--preset`
`--products-detached` `--pwp-analysis` `--pwp-analysis-source` `--pwp-options` `--pwp-profile`
`--radiation-seconds` `--rayleigh-u` `--receipt` `--remap` `--remap-grid`
`--remap-height` `--remap-operator` `--remap-static` `--remap-template` `--remap-template-kind`
`--repo` `--restart-from` `--samehost-column-cost-model` `--samehost-column-costs` `--samehost-devices`
`--samehost-fingerprint-every` `--samehost-layouts` `--samehost-part` `--samehost-partition` `--samehost-ranks`
`--samehost-reference` `--samehost-transport` `--scratch` `--skeb` `--source-table`
`--sppt` `--start-time` `--static` `--stochastic` `--stop-on-refusal`
`--store` `--store-record-all` `--stream-input` `--stream-list-directory` `--streams`
`--tc-climate` `--time-integration-order` `--training-cloud-onset` `--training-decisions` `--training-smooth`
`--training-snow-donor` `--uh-layers` `--view-label` `--wave-input` `--wave-options`
`--waves` `--waves-options` `--wind-farms`

## `woof hex global`

`--accept-licence` `--brand` `--cache-dir` `--cards-per-member` `--chemistry-config`
`--cycle` `--devices` `--earth2-input` `--ensemble-percentiles` `--export-field-set`
`--forecast-arg` `--from-last-hour` `--geog` `--history-every-minutes` `--hours`
`--icechunk-store` `--init-jobs` `--json` `--lagged` `--lead-hours`
`--list` `--max-wait-minutes` `--member` `--members` `--members-per-card`
`--memory-margin` `--model-label` `--no-skeb` `--no-sppt` `--numerics`
`--observation-config` `--output-config` `--output-format` `--physics-row` `--poll-seconds`
`--prepare-ahead` `--rebuild-init` `--row` `--skeb` `--skip`
`--source` `--sppt` `--stage` `--staged` `--stochastic`
`--stochastic-seed` `--table` `--vertical-spec` `--view-label` `--waves`
`--waves-options` `--wind-farms` `--work-dir`

## `woof hex global-cycle`

`--accept-licence` `--brand` `--cache-dir` `--cards-per-member` `--chemistry-config`
`--cycle` `--devices` `--earth2-input` `--ensemble-percentiles` `--export-field-set`
`--forecast-arg` `--forever` `--from-last-hour` `--geog` `--history-every-minutes`
`--hours` `--icechunk-store` `--init-jobs` `--keep` `--lagged`
`--lead-hours` `--max-wait-minutes` `--member` `--members` `--members-per-card`
`--memory-margin` `--model-label` `--no-skeb` `--no-sppt` `--numerics`
`--observation-config` `--output-config` `--output-format` `--physics-row` `--poll-seconds`
`--prepare-ahead` `--rerun` `--row` `--skeb` `--skip`
`--source` `--sppt` `--staged` `--stochastic` `--stochastic-seed`
`--store` `--table` `--vertical-spec` `--view-label` `--waves`
`--waves-options` `--wind-farms` `--work-dir`

## `woof hex globe`

`--again` `--basemap-dir` `--case` `--centre-read` `--columns`
`--columns-exe` `--convert-exe` `--cpu-threads` `--default-layer` `--follow`
`--forecast-done` `--forecast-pid` `--heavy` `--hours` `--idle-minutes`
`--init` `--keep-route` `--keep-work` `--landmask` `--levels`
`--levels-exe` `--levels-from` `--mesh` `--no-cell-centres` `--no-cells`
`--no-keep` `--numerics` `--out` `--poll-seconds` `--products`
`--profile` `--record-all` `--remap` `--renderer-exe` `--run-id`
`--run-name` `--simulation-start` `--store-out` `--tiles-exe` `--tiles-root`
`--until-hour` `--zgrid`

## `woof hex globe-check`

`--hours` `--numerics` `--plan` `--prefix` `--profile`
`--published` `--stage` `--workers`

## `woof hex globe-store`

`--again` `--check` `--cpu-threads` `--forecast-hours` `--hours`
`--init` `--limited-area` `--mesh` `--name` `--no-durable-marks`
`--numerics` `--out` `--previews` `--run-id` `--simulation-start`
`--static` `--store-exe` `--store-mesh-exe` `--store-preview-exe` `--top-level`
`--zgrid`

## `woof hex hillclimb`

`--numerics`

## `woof hex hillclimb batch`

`--cases` `--devices` `--execute` `--like` `--max-new`
`--min-pairs` `--root` `--stop-below` `--store` `--wave`
`--work` `--workers`

## `woof hex hillclimb bench cases`

`--json` `--root` `--split`

## `woof hex hillclimb bench fetch`

`--cases` `--jobs` `--root` `--what`

## `woof hex hillclimb bench manifest`

`--freeze` `--root`

## `woof hex hillclimb bench reduce`

`--keep-output` `--root`

## `woof hex hillclimb bench reference`

`--final` `--out` `--root` `--split`

## `woof hex hillclimb bench run`

`--cases` `--keep-output` `--no-score` `--out` `--root`
`--workers`

## `woof hex hillclimb bench score`

`--json` `--root` `--select`

## `woof hex hillclimb bench submit`

`--keep-output` `--out` `--preflight` `--root` `--workers`

## `woof hex hillclimb bench tolerance`

`--factor` `--out` `--root`

## `woof hex hillclimb compare`

`--components` `--family` `--lead-h` `--metric` `--region`
`--threshold-mm` `--truth` `--var`

## `woof hex hillclimb edit`

`--check` `--devices` `--forecast-prefix` `--keep-history` `--members`
`--no-noise` `--no-products` `--one-lease` `--out` `--print-schema`
`--products-only` `--spec`

## `woof hex hillclimb fast prepare`

`--cache`

## `woof hex hillclimb fast run`

`--batch` `--cache` `--compile` `--curriculum` `--decay`
`--lr` `--minutes` `--no-curriculum` `--out` `--penalty`
`--precision` `--root` `--seed` `--store` `--updates`

## `woof hex hillclimb fast sweep`

`--cache` `--minutes` `--out` `--root` `--seed`
`--store`

## `woof hex hillclimb grad`

`--budget` `--card-seconds` `--case` `--chunk-cols` `--climb`
`--component` `--from` `--max-step` `--mesh` `--no-lease`
`--steps`

## `woof hex hillclimb investigate approve`

`--budget-min` `--by` `--choose` `--json` `--set`

## `woof hex hillclimb investigate plan`

`--at` `--box` `--card-class` `--cycle` `--full-check`
`--json` `--kind` `--lead-h` `--measure` `--other-sources`
`--products` `--radius-km` `--session` `--source` `--template`

## `woof hex hillclimb investigate propose`

`--out`

## `woof hex hillclimb investigate report`

`--json`

## `woof hex hillclimb investigate run`

`--autonomous` `--budget-min` `--card-runner` `--dry-run` `--follow-ups`
`--json` `--redo` `--resume` `--until`

## `woof hex hillclimb investigate session`

`--adopt` `--session`

## `woof hex hillclimb investigate templates`

`--json`

## `woof hex hillclimb maps`

`--bounds` `--case` `--difference-span` `--leads` `--out`
`--root` `--truth` `--var`

## `woof hex hillclimb moves bracket`

`--option` `--out` `--step`

## `woof hex hillclimb moves combine`

`--out`

## `woof hex hillclimb moves interaction`

`--cases` `--store`

## `woof hex hillclimb moves slope`

`--cases` `--store`

## `woof hex hillclimb options`

`--allowed` `--gradient` `--id` `--json`

## `woof hex hillclimb propose`

`--budget` `--climb` `--out`

## `woof hex hillclimb register`

`--root`

## `woof hex hillclimb run`

`--budget` `--cases` `--climb` `--devices` `--inside-lease`
`--keep-output` `--no-lease`

## `woof hex hillclimb schema`

`--out`

## `woof hex hillclimb score`

`--budget` `--card-seconds` `--climb` `--recipe` `--rescore`
`--run-dirs`

## `woof hex hillclimb screen`

`--cases` `--fast` `--leads` `--screen-cases` `--store`

## `woof hex hillclimb status`

`--budget` `--climb` `--json`

## `woof hex hillclimb tools`

`--json`

## `woof hex hillclimb train`

`--cases` `--duration-steps` `--learning-rate` `--out` `--plan`
`--root` `--seed` `--steps`

## `woof hex hillclimb trials add`

`--root` `--store`

## `woof hex hillclimb trials list`

`--store`

## `woof hex hillclimb trials pair`

`--cases` `--store`

## `woof hex hillclimb validate`

`--json` `--root`

## `woof hex hillclimb verify`

`--cases` `--out` `--reuse-run` `--root`

## `woof hex init`

`--boundary-recipe` `--capsule` `--coef-3rd-order` `--condensate-balance` `--deep-soil-donor`
`--deep-soil-keep-above-m` `--deep-soil-model` `--deep-soil-moisture` `--deep-soil-temperature` `--engine`
`--extrap-airtemp` `--first-guess-hydrometeors` `--frac-seaice` `--geog` `--grid`
`--land-surface` `--landuse-table` `--lbc-dir` `--lbc-met` `--masked-skintemp`
`--met` `--nfglevels` `--nfgsoillevels` `--numerics` `--oned-underflow`
`--out` `--physics` `--physics-pin-set` `--physics-profile` `--physics-suite`
`--receipt` `--reference` `--rrfs-worker` `--ruc-soil-step` `--seaice-met`
`--sfc-met` `--soil-contract` `--soil-donor` `--soil-remap` `--start-time`
`--static` `--theta-adv-order` `--tsk-seaice-threshold` `--ugwp-oro` `--use-spechumd`
`--vertical-artifact` `--vertical-cache` `--vertical-spec` `--virtual-factor` `--wait-for-all-boundaries`
`--wif-climatology`

## `woof hex init-source`

`--accept-licence` `--blend-core` `--blend-fallback` `--boundary-cycle` `--case-template`
`--coverage` `--cycle` `--earth2-input` `--from-decoded` `--geog`
`--grid` `--hex-order` `--jobs` `--keep-unordered` `--lead-hours`
`--list` `--member` `--numerics` `--objects-at-once` `--order-map`
`--out-dir` `--outside-init` `--outside-member` `--physics` `--physics-profile`
`--physics-suite` `--remap-window` `--remapper` `--soil-remap` `--source`
`--source-cache` `--staged` `--start-condensate` `--static` `--stop-after`
`--table` `--vertical-spec` `--writer`

## `woof hex intermediate`

`--cycle` `--decoder` `--from-plan` `--grib-dir` `--grid`
`--hours` `--lead-hours` `--margin-km` `--member` `--numerics`
`--out-dir` `--physics-suite` `--point` `--prefix` `--radius-km`
`--source` `--source-cache` `--source-parameters` `--spacing-deg` `--start-condensate`
`--storm-center` `--storm-merge` `--storm-merge-grid` `--storm-merge-input` `--storm-merge-into-member`
`--storm-merge-perturb-member` `--storm-merge-perturb-row` `--storm-merge-perturb-table` `--storm-merge-perturb-vitals` `--storm-merge-radius-km`
`--storm-merge-supplement` `--storm-merge-width-km` `--workers` `--write-hours`

## `woof hex lbc`

`--boundary-recipe` `--coef-3rd-order` `--extrap-airtemp` `--grid` `--lbc-exe`
`--met-dir` `--nfglevels` `--numerics` `--oned-underflow` `--out-dir`
`--physics-mode` `--physics-pin-set` `--physics-suite` `--rrfs-worker` `--start-time`
`--stop-time` `--stream` `--stream-interval-hours` `--theta-adv-order` `--use-spechumd`
`--wif-climatology` `--workers`

## `woof hex lbc-wait`

`--numerics` `--timeout`

## `woof hex levels`

`--again` `--columns` `--columns-exe` `--cpu-threads` `--fields`
`--follow` `--forecast-hours` `--hours` `--idle-minutes` `--landmask`
`--levels-exe` `--levels-subset` `--mesh` `--no-durable-marks` `--numerics`
`--out` `--poll-seconds` `--simulation-start` `--tiles-exe` `--tiles-root`
`--until-hour` `--zgrid`

## `woof hex mesh-check`

`--grid` `--grid-only` `--numerics` `--static`

## `woof hex mesh-plan`

`--background-fit` `--background-km` `--boundary-cycle` `--brand` `--card`
`--cards` `--cards-per-member` `--clobber` `--cull-pad-scale` `--cycle`
`--earth2-input` `--ellipse` `--ensemble-percentiles` `--fine-dx-m` `--forecast-arg`
`--from-last-hour` `--generate` `--geog` `--geometry` `--global-mesh`
`--growth-per-cell` `--halo-km` `--history-every-minutes` `--hold-fine` `--hours`
`--icechunk-store` `--init-jobs` `--jobs` `--json` `--lagged`
`--lead-hours` `--member` `--members` `--members-per-card` `--mesh-exe`
`--model-label` `--name` `--no-skeb` `--no-sppt` `--numerics`
`--out` `--out-dir` `--output-config` `--output-format` `--outside-member`
`--parent-static` `--physics-suite` `--plan-only` `--point` `--prepare-ahead`
`--prepare-only` `--radius-km` `--ramp-cells` `--ramp-onset` `--region`
`--rim-km` `--rim-spacing-km` `--ring-cells` `--ring-factor` `--roster`
`--run` `--shape` `--skeb` `--source` `--source-cache`
`--source-table` `--spec` `--sppt` `--staged` `--start-condensate`
`--static-exe` `--stochastic` `--stochastic-seed` `--template-only` `--transition-factor`
`--vertical-spec` `--view-label` `--vram-gib` `--waves` `--waves-options`
`--zone`

## `woof hex mesh-rotate`

`--center-lat` `--center-lon` `--concentric-tolerance` `--from-center` `--geog`
`--grid` `--no-static` `--nominal-dx-m` `--numerics` `--out`
`--static` `--static-exe`

## `woof hex moving`

`--numerics`

## `woof hex moving case`

`--background-km` `--best-track` `--boundary-field` `--check-minutes` `--cycle`
`--dt-seconds` `--fine-km` `--fine-radius-km` `--from-last-hour` `--geometry`
`--hours` `--lead-hours` `--member` `--object-field` `--object-threshold`
`--out` `--path` `--physics-arg` `--point` `--ramp-onset`
`--segment` `--source` `--static-zones` `--storm` `--target`
`--target-config` `--template` `--tracks`

## `woof hex moving check`

`--arms` `--budget` `--cards` `--cases` `--device`
`--keep-meshes` `--limit` `--lts` `--out` `--rate-shift`

## `woof hex moving fixed`

`--brand` `--cards` `--case` `--casedir` `--device`
`--engine` `--forecast-arg` `--history-every-minutes` `--hours` `--icechunk-store`
`--member` `--model-label` `--out` `--output-config` `--output-format`
`--view-label` `--waves` `--waves-options`

## `woof hex moving operator`

`--carry`

## `woof hex moving plan`

`--at` `--case` `--samples`

## `woof hex moving prepare`

`--case` `--casedir` `--geog` `--threads` `--tile-workers`

## `woof hex moving prepare-member`

`--case` `--casedir` `--folder` `--geog` `--lat`
`--lon` `--name` `--prev` `--rotate-from` `--stitch`
`--threads` `--tile-workers`

## `woof hex moving products`

`--best-track` `--out`

## `woof hex moving run`

`--anticipate-hours` `--anticipate-moves` `--await-within-minutes` `--brand` `--cards`
`--case` `--casedir` `--chain-min-fit` `--check-minutes` `--device`
`--engine` `--forecast-arg` `--geog` `--hold-for-member-seconds` `--hours`
`--icechunk-store` `--max-preparing` `--max-retries` `--max-speculative-members` `--member-clean-script`
`--member-fallback` `--member-retirement-evidence` `--members` `--model-label` `--no-member-fallback`
`--no-prelaunch` `--no-resident` `--no-rotate-template` `--out` `--output-config`
`--output-format` `--prelaunch` `--prep-threads` `--prep-tile-workers` `--resident`
`--resume` `--reuse-km` `--rotate-template` `--scripted-track` `--seal-every-hours`
`--segment-timeout` `--start-member` `--tracker-config` `--tracker-module` `--verdict-timeout`
`--view-label` `--waves` `--waves-options` `--whole-domain-remap` `--zone-carry`

## `woof hex moving stage`

`--best-track` `--case` `--casedir` `--ibtracs-file` `--ibtracs-subset`
`--jobs` `--source` `--staged`

## `woof hex moving template`

`--background-km` `--fine-km` `--fine-radius-km` `--geometry` `--out-dir`
`--ramp-onset` `--threads`

## `woof hex moving-ensemble`

`--case` `--casedir` `--count` `--devices` `--engine`
`--geog` `--hours` `--icechunk-store` `--manifest` `--numerics`
`--out` `--output-config` `--output-format` `--prep-threads` `--retire-member-raw`
`--seed`

## `woof hex oracle-gate`

`--fixtures` `--grid` `--numerics` `--static`

## `woof hex pair`

`--acoustic-substeps` `--analysis` `--analysis-work` `--background-hours` `--balance-series`
`--boundary-fingerprint-every` `--brand` `--cam-coefficient` `--cam-damping-levels` `--case-label`
`--checkpoint-hours` `--chemistry-config` `--convection` `--coupled-ocean-books` `--coupled-ocean-cache-dir`
`--coupled-ocean-device` `--coupled-ocean-grid` `--coupled-ocean-init` `--coupled-ocean-sea-ice` `--coupled-ocean-seconds`
`--coupled-ocean-sst-match` `--coupled-ocean-start-currents` `--coupled-ocean-subcells` `--da-analysis` `--damping-start-m`
`--device-bytes-per-cell` `--device-fixed-mib` `--devices` `--dt` `--dynamics`
`--fingerprint-every` `--fullstep-local-timestep` `--fullstep-lts-buffer-rings` `--fullstep-lts-max-rate` `--fullstep-lts-mode`
`--gpuwm-checkout` `--grid` `--headroom-mib` `--history-codec` `--history-every-minutes`
`--history-field` `--history-from-minutes` `--horiz-mixing` `--hosts` `--hours`
`--iau` `--iau-analysis` `--iau-increment` `--iau-route` `--iau-window-seconds`
`--ice-owner` `--icechunk-store` `--init` `--init-source` `--invariant`
`--jedi-background` `--jedi-soil-levels` `--lbc-dir` `--licence-opt-in` `--local-timestep`
`--local-timestep-buffer-rings` `--local-timestep-classing` `--local-timestep-rates` `--max-wind` `--member-buffers`
`--members` `--memory-margin` `--mesh` `--model-label` `--monotonic`
`--mpas-source` `--native-physics-library` `--native-physics-tables` `--native-pool-reader` `--nest-triggers`
`--ngw` `--no-card` `--no-coupled-ocean-sst-match` `--no-fullstep-local-timestep` `--no-invariant`
`--no-monotonic` `--no-products` `--no-products-detached` `--no-skeb` `--no-sppt`
`--no-store` `--numerics` `--ocean-mode` `--orographic-statistics` `--out`
`--output-config` `--output-format` `--pair-out` `--pbl-cadence` `--physics`
`--physics-backend` `--physics-correct-skip` `--physics-default-backend` `--physics-mode` `--physics-namelist`
`--physics-pin-set` `--physics-profile` `--physics-resources` `--physics-suite` `--preflight`
`--preset` `--products-detached` `--pwp-analysis` `--pwp-analysis-source` `--pwp-options`
`--pwp-profile` `--radiation-seconds` `--rayleigh-u` `--receipt` `--remap`
`--remap-grid` `--remap-height` `--remap-operator` `--remap-static` `--remap-template`
`--remap-template-kind` `--repo` `--restart-from` `--samehost-column-cost-model` `--samehost-column-costs`
`--samehost-devices` `--samehost-fingerprint-every` `--samehost-layouts` `--samehost-part` `--samehost-partition`
`--samehost-ranks` `--samehost-reference` `--samehost-transport` `--scratch` `--skeb`
`--source-table` `--sppt` `--start-time` `--static` `--stochastic`
`--stop-on-refusal` `--store` `--store-record-all` `--stream-input` `--stream-list-directory`
`--streams` `--tc-climate` `--time-integration-order` `--training-cloud-onset` `--training-decisions`
`--training-smooth` `--training-snow-donor` `--uh-layers` `--view-label` `--wave-input`
`--wave-options` `--waves` `--waves-options` `--wind-farms`

## `woof hex param-grad`

`--ad-backend` `--ad-preset` `--assets` `--box` `--branch-judge`
`--card` `--cards` `--case` `--check` `--check-all`
`--check-precision` `--chunk-cols` `--circle` `--columns` `--cumulus`
`--dot-bar` `--dt` `--gfs-start` `--gradient-mesh` `--gradient-plan`
`--grid` `--hrrrv5-rules` `--init` `--inner-model` `--inner-model-keep`
`--knobs` `--levels` `--livetape-capture` `--livetape-fields` `--livetape-max-columns`
`--livetape-plan` `--mesh` `--metric` `--need-host-mib` `--need-mib`
`--no-self-dot` `--numerics` `--oro` `--out` `--params`
`--physics-mode` `--plan` `--proof` `--radiation-seed` `--rank-plans`
`--record-ranks` `--record-route` `--reverse` `--reverse-precision` `--row`
`--runner` `--seed` `--self-dot` `--steps` `--strict`
`--suite` `--tempo-image` `--wait-card`

## `woof hex physics`

`--numerics`

## `woof hex physics import`

`--mesh`

## `woof hex physics list`

`--mesh`

## `woof hex physics resolve`

`--mesh` `--physics` `--physics-mode` `--physics-suite`

## `woof hex physics-resources`

`--numerics`

## `woof hex physics-resources build`

`--build-native-library` `--cache` `--jobs` `--landuse` `--licence-opt-in`
`--mpas-source` `--mpich` `--native-library` `--no-native-library` `--offline`
`--pin-set` `--rrfs-source` `--thompson-tables`

## `woof hex physics-resources fetch`

`--cache` `--from` `--jobs` `--pin-set`

## `woof hex physics-resources resolve`

`--cache`

## `woof hex products`

`--basemap-dir` `--brand` `--case` `--convert-exe` `--curved-quivers`
`--draw-latest` `--ensemble` `--ensemble-frames` `--ensemble-gust` `--ensemble-jobs`
`--ensemble-out` `--ensemble-percentiles` `--ensemble-percentiles-only` `--ensemble-valid-time` `--ensemble-window`
`--forecast` `--frame-jobs` `--global-size` `--history` `--init`
`--jobs` `--keep-frame-cache` `--keep-scratch` `--live-frames` `--mesh`
`--model-label` `--no-global` `--no-member-frames` `--no-mesh-view` `--no-points`
`--no-store` `--numerics` `--out` `--points` `--points-exe`
`--quiver-reference` `--quivers` `--region` `--regional-size` `--remap`
`--renderer-exe` `--scratch` `--simulation-start` `--sounding-every-hours` `--source-label`
`--store-record-all` `--tiles` `--view-label`

## `woof hex recentre`

`--analysis` `--ensemble` `--humidity` `--no-rim-taper` `--numerics`
`--recenter-humidity`

## `woof hex redraw`

`--again` `--bare-frame` `--basemap-dir` `--centre-read` `--cpu-threads`
`--default-layer` `--heavy` `--hours` `--keep-work` `--list`
`--no-cell-centres` `--no-cells` `--numerics` `--only-drawable` `--out`
`--products` `--profile` `--renderer-exe` `--run-id` `--run-name`
`--size` `--tiles` `--tiles-exe` `--view`

## `woof hex regional`

`--background-km` `--boundary-cycle` `--boundary-interval-hours` `--boundary-member` `--boundary-recipe`
`--boundary-source` `--boundary-stream` `--brand` `--card` `--cards-per-member`
`--cycle` `--deep-soil-temperature` `--devices` `--earth2-input` `--ellipse`
`--ensemble-percentiles` `--fine-dx-m` `--forecast-arg` `--geog` `--geometry`
`--gpuwm-checkout` `--grib-dir` `--history-every-minutes` `--hours` `--icechunk-store`
`--init-jobs` `--lagged` `--lbc-jobs` `--lead-hours` `--member`
`--members` `--members-per-card` `--mesh-exe` `--mesh-spec` `--model-label`
`--no-products` `--no-skeb` `--no-sppt` `--numerics` `--output-config`
`--output-format` `--parent-grid` `--parent-history-dir` `--parent-init` `--parent-start`
`--parent-static` `--point` `--prepare-ahead` `--radius-km` `--ramp-onset`
`--recenter-humidity` `--recenter-on` `--row` `--samehost-column-cost-model` `--samehost-column-costs`
`--samehost-devices` `--samehost-layouts` `--samehost-part` `--samehost-partition` `--samehost-ranks`
`--shape` `--skeb` `--skip` `--source` `--source-cache`
`--source-parameters` `--sppt` `--stage` `--start-condensate` `--stochastic`
`--stochastic-seed` `--storm-center` `--storm-merge` `--storm-merge-grid` `--storm-merge-input`
`--storm-merge-into-member` `--storm-merge-perturb-member` `--storm-merge-perturb-row` `--storm-merge-perturb-table` `--storm-merge-perturb-vitals`
`--storm-merge-radius-km` `--storm-merge-supplement` `--storm-merge-width-km` `--table` `--vertical-spec`
`--view-label` `--waves` `--waves-options` `--work-dir` `--workers`

## `woof hex render`

`--basemap-dir` `--compose` `--compose-base-only` `--convert-exe` `--curved-quivers`
`--diagnostics` `--field-set` `--frame-jobs` `--frames` `--grid-label`
`--heavy` `--history` `--init` `--keep-scratch` `--label`
`--mesh` `--model-label` `--nc-format` `--numerics` `--out`
`--overlays` `--products` `--quiver-reference` `--quivers` `--remap`
`--renderer-exe` `--scratch` `--series` `--simulation-start` `--size`
`--source-label` `--tiles` `--view` `--window`

## `woof hex run-plan`

`--accept-licence` `--brand` `--cache-dir` `--cards-per-member` `--chemistry-config`
`--cycle` `--devices` `--earth2-input` `--ensemble-percentiles` `--export-field-set`
`--forecast-arg` `--from-last-hour` `--geog` `--history-every-minutes` `--hours`
`--icechunk-store` `--init-jobs` `--lagged` `--lead-hours` `--max-wait-minutes`
`--member` `--members` `--members-per-card` `--memory-margin` `--model-label`
`--no-skeb` `--no-sppt` `--numerics` `--observation-config` `--output-config`
`--output-format` `--physics-row` `--poll-seconds` `--prepare-ahead` `--row`
`--skeb` `--source` `--sppt` `--staged` `--stochastic`
`--stochastic-seed` `--table` `--vertical-spec` `--view-label` `--waves`
`--waves-options` `--wind-farms` `--work-dir`

## `woof hex s2s`

`--accept-licence` `--analysis-reference` `--brand` `--cache-dir` `--cards-per-member`
`--chemistry-config` `--climatology` `--cycle` `--days` `--devices`
`--dry-run` `--earth2-input` `--energy-climatology` `--energy-table` `--ensemble-percentiles`
`--export-field-set` `--forecast-arg` `--from-last-hour` `--geog` `--history-every-minutes`
`--history-hours` `--hours` `--hub-heights` `--icechunk-store` `--init-jobs`
`--lagged` `--lead-hours` `--max-wait-minutes` `--member` `--members`
`--members-per-card` `--memory-margin` `--mjo-reference` `--model-label` `--no-skeb`
`--no-sppt` `--numerics` `--observation-config` `--ocean-mode` `--ocean-options`
`--output-config` `--output-format` `--physics-row` `--poll-seconds` `--prepare-ahead`
`--prepared-init` `--product-region` `--research-data-license` `--row` `--s2s-export-window`
`--s2s-observations` `--s2s-reference-license` `--seed` `--skeb` `--source`
`--sppt` `--stage` `--staged` `--stochastic` `--stochastic-seed`
`--surface-cycle` `--surface-series` `--surface-source` `--table` `--tc-climate`
`--vertical-spec` `--view-label` `--waves` `--waves-options` `--wind-farms`
`--work-dir`

## `woof hex score`

`--budget` `--config` `--leads` `--numerics` `--out`
`--timeout`

## `woof hex sensitivity`

`--ad-backend` `--ad-grad-prec` `--ad-preset` `--assets` `--boundary-layer`
`--box` `--branch-judge` `--card` `--cards` `--case`
`--check` `--check-all` `--check-precision` `--checked-forward` `--chunk-cols`
`--circle` `--cloud-derivative` `--compiled-card-mib` `--compiled-dycore-kernels` `--compiled-model`
`--compiled-start` `--compiled-tempo` `--compiled-tempo-smooth` `--cumulus` `--dot-bar`
`--dt` `--dycore-levels` `--dycore-only` `--first-gradient` `--gfs-start`
`--gradient-mesh` `--gradient-plan` `--grid` `--hrrrv5-rules` `--init`
`--inner-model` `--inner-model-keep` `--inner-physics` `--inner-physics-keep` `--keep-forward`
`--levels` `--livetape-capture` `--livetape-fields` `--livetape-max-columns` `--livetape-plan`
`--map-level` `--mesh` `--metric` `--need-host-mib` `--need-mib`
`--no-map` `--no-self-dot` `--numerics` `--objectives` `--oro`
`--out` `--physics-mode` `--plan` `--plant-error` `--proof`
`--radiation-seed` `--rank-plans` `--record-ranks` `--record-route` `--reverse`
`--reverse-precision` `--row` `--runner` `--seed` `--self-dot`
`--session` `--session-idle-s` `--session-list` `--session-name` `--session-stop`
`--spill-dir` `--steps` `--strict` `--strict-from` `--suite`
`--tempo-image` `--wait-card`

## `woof hex sources`

`--json` `--numerics` `--table`

## `woof hex store`

`--after-forecast` `--case` `--convert-exe` `--cpu-threads` `--follow`
`--forecast-done` `--forecast-pid` `--heavy` `--history` `--init`
`--keep-route` `--log` `--mesh` `--model-label` `--numerics`
`--out` `--poll-seconds` `--record-all` `--remap` `--renderer-exe`
`--simulation-start` `--store-out` `--until-hour`

## `woof hex surface-series`

`--cycle` `--engine` `--forecast-cycle` `--hours` `--interval-hours`
`--jobs` `--numerics` `--out` `--receipt` `--source`
`--staged` `--static` `--table` `--threads`

## `woof hex surface-update`

`--engine` `--fg-interval` `--numerics` `--out` `--receipt`
`--sfc-prefix` `--start-time` `--static` `--stop-time` `--surface-interval`

## `woof hex swath`

`--numerics`

## `woof hex swath explain`

`--plan` `--slot`

## `woof hex swath metrics`

`--metrics` `--publication-manifest`

## `woof hex swath plan`

`--card` `--cycle-index` `--grid` `--history` `--mesh-exe`
`--metrics` `--no-size` `--out` `--policy` `--state`

## `woof hex tangent`

`--ad-backend` `--ad-preset` `--amplitude` `--assets` `--at`
`--boundary-layer` `--branch-judge` `--card` `--cards` `--case`
`--check-all` `--check-precision` `--chunk-cols` `--cloud-derivative` `--cumulus`
`--dot-bar` `--dt` `--fields` `--gfs-start` `--gradient-mesh`
`--gradient-plan` `--grid` `--hrrrv5-rules` `--init` `--inner-model`
`--inner-model-keep` `--level` `--level-width` `--livetape-capture` `--livetape-fields`
`--livetape-max-columns` `--livetape-plan` `--mesh` `--need-host-mib` `--need-mib`
`--no-self-dot` `--numerics` `--oro` `--out` `--physics-mode`
`--plan` `--proof` `--radiation-seed` `--radius-km` `--rank-plans`
`--record-ranks` `--record-route` `--row` `--runner` `--seed`
`--self-dot` `--steps` `--strict` `--strict-from` `--suite`
`--tempo-image` `--wait-card`

## `woof hex tc-verify`

`--numerics` `--version`

## `woof hex tiles`

`--again` `--basemap-dir` `--centre-read` `--columns` `--columns-exe`
`--cpu-threads` `--default-layer` `--follow` `--heavy` `--hours`
`--idle-minutes` `--keep-work` `--landmask` `--levels` `--levels-exe`
`--levels-from` `--no-cell-centres` `--no-cells` `--numerics` `--out`
`--poll-seconds` `--products` `--profile` `--renderer-exe` `--run-id`
`--run-name` `--tiles-exe` `--until-hour` `--zgrid`

## `woof hex verify-dycore`

`--backend` `--cached-deck` `--comparator` `--compiler` `--jobs`
`--numerics` `--ratchet` `--receipt` `--work-root`

## `woof hex verify-mpas`

`--comparator` `--deck` `--failed-model-exit` `--hex-output` `--numerics`
`--ratchet` `--receipt` `--render` `--work-root`

## `woof hex version`

`--numerics`
