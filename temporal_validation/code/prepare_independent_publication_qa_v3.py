"""Prepare actual-PDF and grayscale figure inspections, never manufacture results."""
from pathlib import Path
from datetime import datetime
import hashlib, json
import fitz
from PIL import Image

D=Path(__file__).resolve().parent
F=D/'final_independent_scientific_figures_v3'
Q=F/'visual_qa_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    manifest_path=F/'manifest.json'
    if not manifest_path.exists():
        print(json.dumps(dict(status='WAIT_REAL_PUBLICATION_FIGURES_NO_QA_CREATED')));return
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    assert not manifest['synthetic'] and manifest['formatting_only_derivation']
    assert [x['data_rows'] for x in manifest['figures']]==[48,20,96]
    for name,dig in manifest['outputs'].items():assert sha(F/name)==dig
    assert not Q.exists();Q.mkdir()
    reports=[]
    for item in manifest['figures']:
        key=item['key'];pdf=F/(key+'.pdf');doc=fitz.open(pdf);assert len(doc)==1
        page=doc[0];spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for line in b['lines'] for s in line['spans'] if s['text'].strip()]
        outside=[]
        for s in spans:
            x0,y0,x1,y1=s['bbox']
            if x0<-.5 or y0<-.5 or x1>page.rect.width+.5 or y1>page.rect.height+.5:outside.append(s)
        assert not outside,(key,outside)
        assert '\ufffd' not in page.get_text()
        pix=page.get_pixmap(matrix=fitz.Matrix(150/72,150/72),alpha=False)
        png=Q/(key+'_pdf150dpi.png');pix.save(png)
        gray=Q/(key+'_pdf150dpi_grayscale.png')
        with Image.open(png) as im:im.convert('L').save(gray)
        with Image.open(F/(key+'.png')) as im:dimensions=im.size
        svg=(F/(key+'.svg')).read_text(encoding='utf8');assert '<text' in svg
        fonts=[]
        for font in page.get_fonts():
            extracted=doc.extract_font(font[0]);fonts.append(dict(name=font[3],embedded_bytes=len(extracted[3])))
        assert all(f['embedded_bytes']>0 for f in fonts)
        reports.append(dict(key=key,source_rows=item['data_rows'],native_pdf_inches=[page.rect.width/72,page.rect.height/72],
          source_png_pixels=list(dimensions),text_spans=len(spans),min_font_size=min(s['size'] for s in spans),
          full_text=page.get_text(),outside_spans=outside,fonts=fonts,
          actual_pdf_preview=dict(path=str(png),sha256=sha(png)),grayscale_preview=dict(path=str(gray),sha256=sha(gray))))
        doc.close()
    report=dict(status='PASS_STRUCTURAL_REAL_PDF_QA_PENDING_MANUAL_COLOR_GRAYSCALE_REVIEW',
      time=datetime.now().astimezone().isoformat(),source_figure_manifest_sha256=sha(manifest_path),reports=reports,
      manual_review_complete=False,model_selection=False,new_targets_read=False,code_sha256=sha(__file__))
    with (Q/'structural_qa.json').open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(status=report['status'],figures=len(reports),font_minima=[r['min_font_size'] for r in reports])))

if __name__=='__main__':main()
