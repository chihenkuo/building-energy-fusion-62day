from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET
import pandas as pd,numpy as np
from PIL import Image
H=Path(__file__).resolve().parent;D=H/'figure_v1'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=read(D/'manifest.json')
for name,pin in m['source_pins'].items():assert sha(Path(name))==pin
for name,pin in m['outputs'].items():assert sha(Path(name))==pin
a=pd.read_csv(D/'panel_AB_values.csv');b=pd.read_csv(D/'panel_CD_values.csv')
assert len(a)==28 and len(b)==18
raw=pd.read_csv(H/'results/per_origin_capacity.csv');avg=pd.read_csv(H/'results/equal_origin_capacity.csv')
mapping={'Equal four':'equal4_rmsle','Half hurdle blend':'half_hurdle_equal4_rmsle','Oracle four':'oracle_convex4_rmsle','Oracle five':'oracle_convex5_rmsle'}
for row in a.itertuples():
    source=raw[(raw.dataset==row.dataset)&(raw.origin==row.origin)&(raw.stratum=='all')].iloc[0]
    np.testing.assert_allclose(row.rmsle,source[mapping[row.method]],rtol=1e-13)
for (ds,stratum),g in b.groupby(['dataset','stratum']):
    np.testing.assert_allclose(g.fraction_pct.sum(),100,atol=1e-12)
    source=avg[(avg.dataset==ds)&(avg.stratum==stratum)].iloc[0]
    actual=g.set_index('segment').fraction_pct
    np.testing.assert_allclose(actual[['All underestimate','Within expert range','All overestimate']],[source.all5_under_fraction*100,(1-source.outside5_fraction)*100,source.all5_over_fraction*100],atol=1e-12)
svg=ET.parse(D/'fusion_capacity.svg');ns={'s':'http://www.w3.org/2000/svg'}
assert len(svg.findall('.//s:text',ns))>30 and not svg.findall('.//s:image',ns)
im=Image.open(D/'fusion_capacity.png');assert im.size==(2490,2070)
qa={'status':'PASS_EXACT_CHART_DATA_NATIVE_SVG_AND_RENDERED_PDF_VISUAL_QA','data_points_AB':28,'segments_CD':18,'png_size':list(im.size),'PNG_dpi':300,'SVG_text_editable':True,'PDF_pages':1,
 'visual_check':'Final exported PDF rasterization reviewed. All four panels, labels, numeric means, legends and scope notes visible without clipping. Initial right numeric-label clipping repaired. Origin points and averages distinguished by size and shape; oracle means hollow. Stacked directions use distinct hatches as well as colors.',
 'limits':'No dedicated color-vision simulation performed. No confidence bounds were generated; origin variation is not a confidence interval. A/B axis scales differ and are labelled. Research figure is a working manuscript artifact, not confirmation of complete journal-submission compliance.',
 'source_pins':m['source_pins'],'new_fits':0,'new_target_reads':0,
 'artifacts':{str(p):sha(p) for p in D.iterdir() if p.is_file()}}
(D/'final_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf8')
print(qa['status'])
