"""Prepare original-resolution grayscale and actual PDF images for manual QA."""
from pathlib import Path
from datetime import datetime
import hashlib,json
import fitz
from PIL import Image

P=Path(__file__).resolve().parent/'completed_development_review_v1/scientific_figures_v1'
OUT=P/'visual_qa_v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert not OUT.exists()
    manifest=json.loads((P/'manifest.json').read_text(encoding='utf8'))
    for name,h in manifest['outputs'].items():assert sha(P/name)==h
    OUT.mkdir();records=[]
    for stem in ['development_autotimes_scores','development_autotimes_gpt2_control_contrasts']:
        Image.open(P/(stem+'.png')).convert('L').save(OUT/(stem+'_grayscale.png'))
        doc=fitz.open(P/(stem+'.pdf'));assert len(doc)==1
        page=doc[0];rect=page.rect
        text=page.get_text();assert '\ufffd' not in text
        boxes=[]
        for block in page.get_text('dict')['blocks']:
            if block['type']!=0:continue
            for line in block['lines']:
                for span in line['spans']:
                    if span['text'].strip():
                        bbox=span['bbox'];assert bbox[0]>=-.01 and bbox[1]>=-.01 and bbox[2]<=rect.width+.01 and bbox[3]<=rect.height+.01
                        boxes.append(dict(text=span['text'],bbox=bbox,font_size=span['size']))
        fonts=[]
        for row in page.get_fonts(full=True):
            xref=row[0];name,ext,font_type,data=doc.extract_font(xref)
            assert len(data)>0
            fonts.append(dict(name=name,extension=ext,font_type=font_type,embedded_bytes=len(data)))
        assert min(b['font_size'] for b in boxes)>=8.99
        page.get_pixmap(matrix=fitz.Matrix(150/72,150/72),alpha=False).save(OUT/(stem+'_pdf150dpi.png'))
        records.append(dict(stem=stem,png_sha256=sha(P/(stem+'.png')),svg_sha256=sha(P/(stem+'.svg')),
            pdf_sha256=sha(P/(stem+'.pdf')),text_spans=boxes,embedded_fonts=fonts,
            grayscale=str(OUT/(stem+'_grayscale.png')),pdf_render=str(OUT/(stem+'_pdf150dpi.png'))))
    result=dict(status='TWO_AUTOTIMES_FIGURES_PDF_FONT_AND_BBOX_CHECKS_COMPLETE_PENDING_VISUAL_REVIEW',
        time=datetime.now().astimezone().isoformat(),source_figure_manifest_sha256=sha(P/'manifest.json'),
        figures=records,minimum_font_points=9,visual_qa_complete=False,code_sha256=sha(__file__))
    with (OUT/'structural_qa.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(status=result['status'],figures=2,embedded_fonts=True,all_text_within_page=True)),flush=True)
if __name__=='__main__':main()
