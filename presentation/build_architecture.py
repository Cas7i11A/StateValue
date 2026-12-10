"""Create an editable one-slide PPTX and matching PDF/SVG/PNG architecture."""
import html
import math
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

from architecture_diagram import draw_architecture

W,H=960,540
OUT=Path(__file__).resolve().parent
BG,NAVY,TEAL,LINE='#F7F8FA','#142536','#0A7E80','#D9E3E8'
pdfmetrics.registerFont(TTFont('Body','/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('Bold','/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf'))


def add_link(slide, pdf, points, color=TEAL, dashed=False, start=False, end=True, svg=None):
    pdf.setStrokeColor(HexColor(color));pdf.setLineWidth(1.5)
    pdf.setDash([4,3] if dashed else [])
    path=pdf.beginPath();path.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:path.lineTo(x,H-y)
    pdf.drawPath(path);pdf.setDash([])
    for (x1,y1),(x2,y2) in zip(points,points[1:]):
        line=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Pt(x1),Pt(y1),Pt(x2),Pt(y2))
        line.line.color.rgb=RGBColor.from_string(color[1:]);line.line.width=Pt(1.5)
        if dashed:line.line.dash_style=MSO_LINE_DASH_STYLE.DASH
    if svg is not None:
        dash=' stroke-dasharray="4 3"' if dashed else ''
        svg.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y in points)}" fill="none" stroke="{color}" stroke-width="1.5"{dash}/>')
    for tip,previous in ([(points[-1],points[-2])] if end else [])+([(points[0],points[1])] if start else []):
        x,y=tip;dx,dy=x-previous[0],y-previous[1];length=math.hypot(dx,dy);ux,uy=dx/length,dy/length
        verts=[(x,y),(x-8*ux+4*uy,y-8*uy-4*ux),(x-8*ux-4*uy,y-8*uy+4*ux)]
        arrow=slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE,Pt(x-4*ux-4),Pt(y-4*uy-4),Pt(8),Pt(8))
        arrow.rotation=(math.degrees(math.atan2(dy,dx))+90)%360
        arrow.fill.solid();arrow.fill.fore_color.rgb=RGBColor.from_string(color[1:]);arrow.line.fill.background()
        p=pdf.beginPath();p.moveTo(verts[0][0],H-verts[0][1])
        for xx,yy in verts[1:]:p.lineTo(xx,H-yy)
        p.close();pdf.setFillColor(HexColor(color));pdf.drawPath(p,fill=1,stroke=0)
        if svg is not None:svg.append(f'<polygon points="{" ".join(f"{xx},{yy}" for xx,yy in verts)}" fill="{color}"/>')


def main():
    prs=Presentation();prs.slide_width=Inches(W/72);prs.slide_height=Inches(H/72)
    slide=prs.slides.add_slide(prs.slide_layouts[6]);slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor.from_string(BG[1:])
    pdf=canvas.Canvas(str(OUT/'StateValue_Architecture.pdf'),pagesize=(W,H))
    pdf.setTitle('StateValue system architecture')
    pdf.setFillColor(HexColor(BG));pdf.rect(0,0,W,H,fill=1,stroke=0)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="1920" height="1080">',f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    def rect(x,y,w,h,fill='#FFFFFF',border=None,radius=10,dashed=False):
        shape=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,Pt(x),Pt(y),Pt(w),Pt(h))
        if radius:shape.adjustments[0]=min(radius/min(w,h),.3)
        shape.fill.solid();shape.fill.fore_color.rgb=RGBColor.from_string(fill[1:])
        if border:
            shape.line.color.rgb=RGBColor.from_string(border[1:]);shape.line.width=Pt(.8)
            if dashed:shape.line.dash_style=MSO_LINE_DASH_STYLE.DASH
        else:shape.line.fill.background()
        pdf.setFillColor(HexColor(fill));pdf.setStrokeColor(HexColor(border or fill));pdf.setLineWidth(.8);pdf.setDash([4,3] if dashed else [])
        pdf.roundRect(x,H-y-h,w,h,radius,fill=1,stroke=bool(border));pdf.setDash([])
        dash=' stroke-dasharray="4 3"' if dashed else ''
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{border or fill}" stroke-width="0.8"{dash}/>')

    def text(x,y,w,h,content,size=18,color=NAVY,bold=False):
        lines=[]
        for paragraph in content.split('\n'):
            line=''
            for word in paragraph.split(' '):
                trial=(line+' '+word).strip()
                if pdfmetrics.stringWidth(trial,'Bold' if bold else 'Body',size)>w*.97 and line:lines.append(line);line=word
                else:line=trial
            lines.append(line)
        lead=size*1.22;assert len(lines)*lead<=h+3,(content,lines,h)
        assert x>=0 and y>=0 and x+w<=W and y+h<=H
        box=slide.shapes.add_textbox(Pt(x),Pt(y),Pt(w),Pt(h));frame=box.text_frame
        frame.margin_top=frame.margin_bottom=frame.margin_left=frame.margin_right=0;frame.word_wrap=False
        for index,line in enumerate(lines):
            p=frame.paragraphs[0] if index==0 else frame.add_paragraph();p.text=line;p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color[1:]);p.line_spacing=Pt(lead);p.space_before=p.space_after=Pt(0)
            pdf.setFont('Bold' if bold else 'Body',size);pdf.setFillColor(HexColor(color));pdf.drawString(x,H-y-size-index*lead,line)
            weight='bold' if bold else 'normal'
            svg.append(f'<text x="{x}" y="{y+size+index*lead}" font-family="Arial,DejaVu Sans,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(line)}</text>')

    def link(points,**kwargs):add_link(slide,pdf,points,svg=svg,**kwargs)
    text(44,20,500,18,'STATEVALUE / SYSTEM ARCHITECTURE',10,TEAL,True)
    text(44,62,872,68,'What we built: experiment + cache-control harness',29,NAVY,True)
    draw_architecture(rect,text,link)
    text(44,490,872,20,'Navy: requests / data · Teal: cache commands · Dashed: planned policy · Global single-prefix control',10,NAVY)
    rect(44,519,872,2,fill=TEAL,radius=0)
    slide.notes_slide.notes_text_frame.text=(
        'The left side contains frozen workloads and explicitly scripted actions. The solid boxes in the center are our Python code: '
        'a replay/measurement runner and a cache-control adapter. The runner sends requests and measures the responses, while the adapter '
        'uses existing cache APIs after checking quiescence. On the right, vLLM performs inference and GPU block LRU, and LMCache supplies CPU '
        'storage and KV store/restore. Results are saved below. The dashed policy hook is planned, not implemented. Retain is not a pin; '
        'offload reuses an already stored CPU copy; invalidation is global.')
    prs.save(OUT/'StateValue_Architecture.pptx');pdf.showPage();pdf.save()
    svg.append('</svg>');(OUT/'StateValue_Architecture.svg').write_text('\n'.join(svg))
    import pymupdf
    doc=pymupdf.open(OUT/'StateValue_Architecture.pdf');doc[0].get_pixmap(matrix=pymupdf.Matrix(2,2)).save(str(OUT/'StateValue_Architecture.png'))
    print('Editable architecture PPTX and matching PDF/SVG/PNG created.')


if __name__=='__main__':main()
