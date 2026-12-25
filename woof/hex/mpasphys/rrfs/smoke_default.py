"""The four places where the default smoke scheme leaves NOAA's words; strict numerics runs the pinned graph as it is.

* Washout (module_wetdep_ls.F90:56,77 and mpas_smoke_wrapper.F90:584).  The scheme takes, in each layer, the share of
  the cloud water that turns to rain: rain rate over the column's rising cloud water, frc = R / sum(w rho qc dz), in
  1/m.  The share turned in one step is frc*w*dt, and it sums to the rain.  The module has the layer's mass per area,
  rho*dz, where the step belongs, and the wrapper hands it water vapour where WRF-Chem hands it cloud water, so smoke
  was rained out of air with no cloud and a run with a shorter step lost more of it.  On 66,481 raining columns of a
  2.5 km winter storm the column lost 34 % of its smoke in an hour at an 18 s step and 54 % at 3 s; the closure as
  written loses 11 % at any step.
* The hour of the plume and of the emission (mpas_smoke_wrapper.F90:447).  The call that spreads each hour's emission
  over the plume was made on the step that ENDS on the hour, which still holds the fires of the hour before, so every
  hour after the first burned the hour before it; and a step that does not divide the hour met the test only where the
  two agreed (every 7 hours at 14 s).  It is made on the first step that starts in the hour.
* The two deposition fluxes (module_wetdep_ls.F90:79-81, dep_dry_mod_emerson.F90:217).  The Registry declares both in
  ug m-2 s-1.  The dry one held ten times the running total, the wet one a running total of 100 times the flux with the
  sign turned.  Both hold the flux of the step.
"""

DUE = '''// The first step that starts in an interval of the plume clock, and the run's second step.
SDDEV bool smoke_plume_due(int ktau,float dt,int minutes) {
if(ktau==2)return true;
if(ktau<2)return false;
double every=60.0*(minutes>0?minutes:1),now=double(ktau-1)*double(dt),before=double(ktau-2)*double(dt);
// A step of 20/3 s is held in 32 bits: half its last digit, over the run so far, is not a missed hour.
double slack=1.e-3+1.e-7*now;
return floor((now+slack)/every)>floor((before+slack)/every);
}

'''
CLOCK = '((sd_mod(int(curr_secs),sd_max(1,(60 * plumerisefire_frq))) == 0) || (ktau == 2))'
PHASE_CLOCK = '(sd_mod(int(curr_secs),sd_max(1,60*plumerisefire_frq))==0 || ktau==2)'
NEW_CLOCK = 'smoke_plume_due(ktau,dt,plumerisefire_frq)'

_EDITS = (
    ('factor = sd_max(0.f,sd_mul(sd_mul(sd_mul(frc(i,j),rho(i,k,j)),dz8w(i,k,j)),vvel(i,k,j))); // L77',
     'factor = sd_max(0.f,sd_mul(sd_mul(frc(i,j),dt),vvel(i,k,j)));'),
    ('wetdep_ls(state,arena,dt,g,chem,rainncv,qv,rho_phy,', 'wetdep_ls(state,arena,dt,g,chem,rainncv,qc_vis,rho_phy,'),
    ('var_sum_clw(i,j) = 0.f; // L44', 'var_sum_clw(i,j) = 0.f; // L44\nwetdep_resolved(i,j,nv) = 0.f;'),
    ('factor_diag = sd_mul(sd_mul(sd_mul(dvar,sd_sub(p_phy(i,(k + 1),j),p_phy(i,k,j))),100.f),one_over_gravdt); // L79',
     'factor_diag = sd_mul(sd_mul(sd_mul(dvar,rho(i,k,j)),dz8w(i,k,j)),one_over_dt);'),
    ('drydep_flux(i,j,nv) = sd_add(drydep_flux(i,j,nv),sd_mul(sd_mul(sd_mul(sd_mul(chem(i,k,j,nv),rho_phy(i,k,j)),'
     'ddvel(i,j,nv)),dt),10.f)); // L217',
     'drydep_flux(i,j,nv) = sd_mul(sd_mul(chem(i,k,j,nv),rho_phy(i,k,j)),ddvel(i,j,nv));'),
    (CLOCK, NEW_CLOCK),
)


def source(text):
    """The graph of either pin with the default's forms, before its column lowering."""
    for old, new in _EDITS:
        if text.count(old) != 1:
            raise ValueError(f'smoke source changed ({text.count(old)}): {old[:90]}')
        text = text.replace(old, new, 1)
    at = text.index('SDDEV void wetdep_ls(')
    return text[:at] + DUE + text[at:]


def phase_clock(text, common):
    """The clock the phases repeat, in the form the wrapper itself carries."""
    return common.replace(PHASE_CLOCK, NEW_CLOCK) if 'SDDEV bool smoke_plume_due(' in text else common
