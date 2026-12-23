"""Summarize fixed diagnostic outputs only; no raw data/model access."""
from pathlib import Path
import hashlib
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE/'run_v1'
OUT=HERE/'interpretation_v1'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pct(x):
    return 'unknown' if pd.isna(x) else f'{100*float(x):.2f}%'

def main():
    assert not OUT.exists()
    OUT.mkdir()
    m=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
    assert m['status']=='completed'
    for name,digest in m['artifacts_sha256'].items():
        assert sha(RUN/name)==digest,name
    s=pd.read_csv(RUN/'stratified_summary.csv')
    p=pd.read_parquet(RUN/'pair_horizon_outcomes.parquet')
    snap=pd.read_parquet(RUN/'cutoff_snapshots.parquet')
    states=s.loc[(s.outcome_view=='clean')&(s.meter=='all')&(s.stratification=='prior_state')]
    meter=s.loc[(s.outcome_view=='clean')&(s.meter!='all')&(s.stratification=='prior_state')&(s.prior_state=='zero')]
    unknown=s.loc[(s.meter=='all')&(s.stratification=='prior_state')&(s.prior_state=='unknown')]
    joint=s.loc[(s.outcome_view=='clean')&(s.meter=='all')&(s.stratification=='state_by_historical_zero_bin')]
    # Known-history outcome distributions should be equal across scopes because legacy exclusions
    # at these three cutoffs only concern pairs with unknown eligible clean history.
    raw_known=p.loc[(p.outcome_view=='raw')&p.history_known].sort_values(['cutoff','horizon','building_id','meter'])
    clean_known=p.loc[(p.outcome_view=='clean')&p.history_known].sort_values(['cutoff','horizon','building_id','meter'])
    checkcols=['cutoff','horizon','building_id','meter','future_n','future_zero_n']
    pd.testing.assert_frame_equal(raw_known[checkcols].reset_index(drop=True),clean_known[checkcols].reset_index(drop=True))
    support=[]
    for cutoff,g in snap.groupby('cutoff'):
        zero=g.prior_state.eq('zero'); known=g.history_known
        support.append(dict(cutoff=str(cutoff.date()),roster_pairs=len(g),buildings=int(g.building_id.nunique()),
            history_known_pairs=int(known.sum()),history_unknown_pairs=int((~known).sum()),
            zero_pairs=int(zero.sum()),positive_pairs=int(g.prior_state.eq('positive').sum()),
            zero_left_censored_no_prior=int((zero & g.left_censor_reason.eq('no_prior_observation')).sum()),
            zero_left_censored_gap=int((zero & g.left_censor_reason.eq('gap')).sum()),
            zero_observed_onset=int((zero & g.left_censor_reason.eq('observed_transition')).sum()),
            zero_run_gt168h_pairs=int((zero & g.observed_run_hours.gt(168)).sum()),
            known_latest_age_gt168h_pairs=int((known & g.age_hours.gt(168)).sum()),
            pairs_with_observed_history_transitions=int(g.observed_history_transitions.gt(0).sum()),
            total_observed_history_transitions=int(g.observed_history_transitions.sum())))
    payload=dict(status='completed_descriptive_only',run_manifest_sha256=sha(RUN/'manifest.json'),
        primary_scope='clean outcomes from frozen clean history',secondary_scope='all raw outcomes from identical frozen clean history',
        known_history_raw_and_clean_counts_and_zeros_equal=True,
        no_model_fit_or_admission=True,no_july_or_later_reads=True,
        history_support=support,
        all_meter_state_results=json.loads(states.to_json(orient='records')),
        prior_zero_per_meter=json.loads(meter.to_json(orient='records')),
        unknown_history_scope_comparison=json.loads(unknown.to_json(orient='records')),
        historical_rate_stratified_results=json.loads(joint.to_json(orient='records')),
        source_sha256={str(x.relative_to(HERE)):sha(x) for x in [Path(__file__),RUN/'manifest.json',RUN/'stratified_summary.csv',RUN/'pair_horizon_outcomes.parquet',RUN/'cutoff_snapshots.parquet']})
    (OUT/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# Training-only observed-state persistence: descriptive results','',
        'A frozen last observed state is strongly associated with future observed zero occupancy in these January–June windows. Aggregate persistence among pairs last observed at zero decreases across the three horizons. This is not uniform across meter types or historical-zero-rate strata, and does not establish incremental predictive value over a model using historical level, calendar and weather. No model was trained or promoted.','',
        'The complete raw cache contains 9,898,185 rows; the authorized clean history pool contains exactly 9,543,337 rows. The retrospective metadata roster contains 2,369 building–meter pairs across 1,442 buildings. History cutoffs are February 1, March 1 and April 1; all outcome timestamps are before June 2. The run completed in 60.95 seconds using at most two threads.','',
        '## Frozen state and future observed zeros','',
        'Primary scope: clean outcomes. Fractions below use actual observed rows, never missing-hour zeros. Fixed roster membership is maintained across horizons; actual support can differ.','',
        '| Cutoff | Prior observed state | Roster pairs | Days 1–7 zero fraction (observed rows) | Days 8–30 | Days 31–62 |',
        '|---|---|---:|---:|---:|---:|']
    for (cutoff,state),g in states.loc[states.prior_state.ne('unknown')].groupby(['cutoff','prior_state']):
        g=g.set_index('horizon')
        vals=[f"{pct(g.loc[h,'observed_zero_fraction_micro'])} ({int(g.loc[h,'observed_hours']):,})" for h in ['days_01_07','days_08_30','days_31_62']]
        lines.append(f"| {cutoff} | {state} | {int(g.iloc[0].roster_pairs)} | {' | '.join(vals)} |")
    lines += ['',
        'The corresponding pair-macro near/far fractions for prior-zero pairs are 79.19%/64.82% (February cutoff), 83.51%/67.89% (March), and 76.04%/50.85% (April). Thus the pooled decrease is not solely a change in weights toward pairs with more observed hours. It still does not isolate a causal decay mechanism.','',
        '## Meter heterogeneity','',
        '| Cutoff | Meter | Prior-zero roster pairs | Days 1–7 | Days 8–30 | Days 31–62 | Observed pairs near/far |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for (cutoff,met),g in meter.groupby(['cutoff','meter']):
        g=g.set_index('horizon'); first=g.loc['days_01_07']; last=g.loc['days_31_62']
        vals=[pct(g.loc[h,'observed_zero_fraction_micro']) for h in ['days_01_07','days_08_30','days_31_62']]
        lines.append(f"| {cutoff} | {met} | {int(first.roster_pairs)} | {' | '.join(vals)} | {int(first.future_observed_pairs)}/{int(last.future_observed_pairs)} |")
    lines += ['',
        'For the April cutoff, meter 1 declines from 87.43% to 37.13%, while meter 2 rises from 50.65% to 59.79% and meter 3 rises from 71.65% to 77.70%. A universal monotone persistence law would be inconsistent with these descriptive aggregates. Meter/calendar/season differences remain unisolated.','',
        '## Historical rate, censoring and missing support','',
        'Historical zero rate is strongly related to both cutoff state and future occupancy. As one prespecified-bin example, among April-cutoff pairs with historical zero fraction in (0.1,0.5], 49 prior-zero pairs have future zero fractions of 51.03% near and 52.90% far; 88 prior-positive pairs have 18.55% and 20.84%. This residual within-bin association is suggestive only: bins are coarse and do not control weather, calendar, building, exact rate or load magnitude. The overall decline is therefore not evidence that every conditional state signal decays.','',
        '| Cutoff | History known/unknown pairs | Prior-zero pairs | Zero-run left-censored: start/gap | Zero runs with observed onset | Zero runs >168 h | Known pairs with latest age >168 h |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for x in support:
        lines.append(f"| {x['cutoff']} | {x['history_known_pairs']}/{x['history_unknown_pairs']} | {x['zero_pairs']} | {x['zero_left_censored_no_prior']}/{x['zero_left_censored_gap']} | {x['zero_observed_onset']} | {x['zero_run_gt168h_pairs']} | {x['known_latest_age_gt168h_pairs']} |")
    lines += ['',
        'At the March cutoff, 241 known-history pairs have no observation in the preceding seven days. Only 150 of 162 prior-zero pairs and 1,858 of 2,086 prior-positive pairs have first-week clean outcome support; later horizons recover more support. Those absent observations remain unknown. All per-horizon pair/building/observed-hour counts and per-pair outcome fractions are saved. A long observed run already present at the first available record has an unknown true onset; a gap also prevents certainty about continuity.','',
        '## Clean versus all-raw outcome scope','',
        'For these specific three cutoffs, known-history pairs have exactly equal clean/raw observed counts and zero counts, verified row-group by row-group. The raw/clean difference lies entirely in unknown-history pairs under the legacy exclusions and delayed clean starts. Thus the clean scope hides a material part of the raw scoring distribution, even though the known-history persistence figures match.','',
        '| Cutoff | Horizon | Unknown-history clean rows / zero fraction | Unknown-history raw rows / zero fraction |',
        '|---|---|---:|---:|']
    for (cutoff,h),g in unknown.groupby(['cutoff','horizon']):
        g=g.set_index('outcome_view'); clean=g.loc['clean']; raw=g.loc['raw']
        lines.append(f"| {cutoff} | {h} | {int(clean.observed_hours):,} / {pct(clean.observed_zero_fraction_micro)} | {int(raw.observed_hours):,} / {pct(raw.observed_zero_fraction_micro)} |")
    lines += ['',
        'Legacy outcome groups are reported separately and their counts/zero counts reconcile exactly to every all-row total. No legacy row is silently deleted from the raw view, no future raw label enters a historical feature, and no model training pool is expanded. Observed zero means only a zero recorded reading; it does not establish a physical operating state or sensor fault.','',
        '## What this permits next','',
        'These results support testing a separately registered direct model with cutoff-frozen history and explicit horizon, against an otherwise matched direct control. They do not justify a survival/HMM mechanism, a learned gate, a novelty claim or a promise of RMSLE improvement. Incremental history level/coverage and state/duration contributions require matched ablations. July–August remains development, and no September–December or 2017 evidence is provided here.','',
        'Three outcome windows overlap between origins, observations cluster within buildings and time, and cohort exposure is retrospective. No independent-hour significance tests or confidence intervals are claimed. Theoretical roster-grid hours are a reference denominator, not verified installed-meter exposure.','',
        '## Evidence and checks','',
        '- `run_v1/cutoff_snapshots.parquet`: 7,107 pair/cutoff snapshots with unknowns and censor flags.',
        '- `run_v1/pair_horizon_outcomes.parquet`: 42,642 complete pair/cutoff/horizon/view rows.',
        '- `run_v1/stratified_summary.csv`: 4,536 predeclared stratum summaries, including per-meter state × historical-rate bins, age/run bins and support.',
        '- `run_v1/legacy_summary.csv`: all-raw and clean legacy strata with known/unknown state.',
        '- `run_v1/validation.json`: strict cutoff/future-poison invariance, IDs, missing outcome preservation, exact source hashes and pair/legacy count reconciliation passed.',
        f"- Run manifest SHA256: `{sha(RUN/'manifest.json')}`.",
        f"- Frozen runner SHA256: `{m['source_sha256']['stage3/state_history_diagnostics/run_diagnostics.py'] if 'stage3/state_history_diagnostics/run_diagnostics.py' in m['source_sha256'] else m['source_sha256'][str(Path('stage3/state_history_diagnostics/run_diagnostics.py'))]}`.",
        '- Report provenance and compact numerical tables: `interpretation_v1/summary.json`.','']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':'completed','report':str(OUT/'report.md'),'summary':str(OUT/'summary.json'),'run_manifest_sha256':sha(RUN/'manifest.json')},ensure_ascii=False))

if __name__=='__main__': main()
