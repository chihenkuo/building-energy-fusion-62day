"""Plot already-audited descriptive aggregates; no model or energy-label reads."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'weather_residual_diagnostic_v1' / 'lag73_all_strata.csv'
OUT = ROOT / 'weather_error_composition_figure_v1'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=False)
    before = sha(SOURCE)
    df = pd.read_csv(SOURCE)
    df = df[(df.model == 'full_meter_lgb_standard_clock_context') & (df.domain == 'all')]
    states = ['within_minmax', 'above_max']
    labels = ['Within fitting range', 'Above fitting maximum']
    selected = []
    for state in states:
        rows = df[df.support_status == state].set_index('actual_descriptor')
        assert len(rows) == 3
        total, zero, positive = (rows.loc[k] for k in ['all', 'recorded_zero', 'recorded_positive'])
        assert int(total.n) == int(zero.n + positive.n)
        assert np.isclose(total.SSE_log, zero.SSE_log + positive.SSE_log, atol=1e-6)
        selected.append(dict(support=state, n=int(total.n), zero_n=int(zero.n),
                             zero_row_percent=100*zero.n/total.n,
                             zero_error_percent=100*zero.SSE_log/total.SSE_log,
                             rmsle_all=float(total.RMSLE), rmsle_zero=float(zero.RMSLE),
                             rmsle_positive=float(positive.RMSLE)))
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.titleweight':'bold', 'pdf.fonttype':42})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1))
    fig.subplots_adjust(left=.075, right=.98, bottom=.27, top=.78, wspace=.3)
    x = np.arange(2)
    colors = ['#385D82','#CC713C','#769C73']
    for j,(key,label,color) in enumerate([('zero_row_percent','Share of rows',colors[0]),
                                          ('zero_error_percent','Share of squared log error',colors[1])]):
        bars=axes[0].bar(x+(j-.5)*.31,[s[key] for s in selected],.29,color=color,label=label)
        axes[0].bar_label(bars,fmt='%.1f%%',padding=3,fontsize=9)
    axes[0].set(ylim=(0,86),ylabel='Recorded-zero share (%)', title='A  Few zero readings account for much of the error')
    axes[0].legend(frameon=False,loc='upper left',fontsize=8)
    for j,(key,label,color) in enumerate([('rmsle_all','All readings',colors[0]),
                                          ('rmsle_zero','Recorded zero',colors[1]),
                                          ('rmsle_positive','Recorded positive',colors[2])]):
        bars=axes[1].bar(x+(j-1)*.23,[s[key] for s in selected],.21,color=color,label=label)
        axes[1].bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
    axes[1].set(ylim=(0,4.3),ylabel='Native-unit RMSLE', title='B  Positive-reading error is lower above the range')
    axes[1].legend(frameon=False,loc='upper left',fontsize=8)
    for ax in axes:
        ax.set_xticks(x,labels)
        ax.grid(axis='y',alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle('Temperature support does not by itself explain prediction failure',x=.075,ha='left',y=.96,fontsize=15,weight='bold')
    fig.text(.075,.865,'Full-data clock/context LightGBM | Reused July-August 2016 development | Descriptive, one seed',fontsize=10)
    fig.text(.075,.135,'Support: centered mean of 73 observed weather rows, compared with each site-meter fitting range.\n'
             'Within: 2,380,909 rows; above: 1,058,808 rows; 20,555 rows with missing weather excluded from these groups.\n'
             'Zero/positive groups use observed outcomes only for diagnosis. This is not a deployable gate or evidence of cause.',
             fontsize=9,linespacing=1.5,va='top',color='#40454A')
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/f'weather_error_composition.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    assert sha(SOURCE)==before
    record={'source':str(SOURCE),'source_sha256':before,'values':selected,
            'scope':'Audited aggregate-only exploratory plot; no new model, prediction, target or sealed-data reads.',
            'artifacts':{p.name:sha(p) for p in OUT.iterdir()}}
    (OUT/'plotted_data.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2))

if __name__=='__main__':
    main()
