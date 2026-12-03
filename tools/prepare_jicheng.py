"""Prepare traceable classical-text records from pinned public jc.data HTML."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,json,re,unicodedata,copy
from urllib.parse import quote
from lxml import html,etree

FORMULA='contains(concat(" ",normalize-space(@class)," ")," h-formula ")'
def text(node):
    value=copy.deepcopy(node)
    for br in value.xpath('.//br'):br.tail="\n"+(br.tail or "")
    return "".join(value.itertext()).strip()
def formulas(node):
    result=[]
    for block in node.xpath('self::*['+FORMULA+'] | .//*['+FORMULA+']'):
        paragraphs=block.xpath('.//p')
        if not paragraphs:continue
        title=text(paragraphs[0])
        name=title.split(chr(0xff1a))[0].split(":")[0].strip()
        name=re.sub(r"\u65b9$","",name)
        if not re.fullmatch(r"[\u3400-\u9fff]{1,20}(?:\u6e6f|\u6563|\u4e38|\u4e39|\u818f|\u98f2|\u65b9)",name):name=None
        row={'name':name,'title_original':title,'source_xpath':block.getroottree().getpath(block),'text_original':text(block),'composition_text':text(paragraphs[1]) if len(paragraphs)>1 else '',
             'preparation_text':"\n".join(text(p) for p in paragraphs[2:]),'ingredients_parse_status':'unparsed'}
        if len(paragraphs)>1:
            p=paragraphs[1];children=list(p);labels=[];amounts=[]
            if children and all(child.tag=='small' for child in children):
                labels=[(p.text or "").strip()]+[(child.tail or "").strip() for child in children[:-1]]
                amounts=[text(child) for child in children]
                if len(labels)==len(children) and all(re.fullmatch(r'[^\s\d\u3002\uff0c,\uff1b;:]+',name) for name in labels):
                    row['ingredients']=labels
                    row['ingredient_details']=[{'name':name,'quantity_original':dose} for name,dose in zip(labels,amounts)]
                    row['ingredients_parse_status']='explicit_html_name_quantity_pairs'
        result.append(row)
    return result

def parse_book(path,book,revision,max_chars=600):
    source=path.read_text(encoding='utf-8-sig')
    root=html.fragment_fromstring(source,create_parent='main')
    headings={};records=[];orphans=[];excluded=Counter();blocks=0
    for node in root:
        if not isinstance(node.tag,str):continue
        if node.tag in ('header','script','style','nav'):continue
        if re.fullmatch(r'h[1-6]',node.tag):
            level=int(node.tag[1]);headings={k:v for k,v in headings.items() if k<level};headings[level]=text(node);continue
        names=[v for k,v in sorted(headings.items())]
        if not names or any(re.search(r'\u5e8f|\u51e1\u4f8b|\u76ee\u9304|\u63d0\u8981|\u6821\u6b63.*\u758f',h) for h in names):
            excluded['front_matter_blocks']+=1;continue
        attached=formulas(node)
        is_formula=bool(node.xpath('self::*['+FORMULA+']'))
        if is_formula:
            if records and records[-1]['chapter_path']==names:records[-1]['formula'].extend(attached)
            else:
                orphans.extend(attached)
                blocks+=1
                value=text(node)
                ident="jc_"+sha256((book+"|standalone|"+str(blocks)+"|"+value).encode()).hexdigest()[:24]
                records.append({"id":ident,"book":book,"chapter":names[0],"section":names[-1],
                    "chapter_path":names,"clause_no":node.get("id") or f"formula_{blocks}","chunk_index":0,
                    "record_type":"standalone_formula","text":value,"text_embed":unicodedata.normalize("NFKC",value),
                    "formula":attached,"source_url":"https://jicheng.tw/tcm/book/"+quote(book,safe="")+"/index.html",
                    "source_repository":"https://gitlab.com/jicheng/jc.data","source_revision":revision,
                    "source_file":"pages/book/"+book+"/index.html","source_xpath":node.getroottree().getpath(node),
                    "source_html_sha256":sha256(path.read_bytes()).hexdigest(),"preparation_method":"jc.data standalone formula; no fabricated clause attachment"})
            continue
        main=copy.deepcopy(node)
        for formula in main.xpath('.//*['+FORMULA+']'):formula.drop_tree()
        value=text(main)
        if not value:continue
        blocks+=1;chunks=[];part=''
        for sentence in re.split(r'(?<=[\u3002\uff01\uff1f])',value):
            if part and len(part)+len(sentence)>max_chars:chunks.append(part);part=''
            part+=sentence
        if part:chunks.append(part)
        anchor=node.get('id') or next(iter(node.xpath('.//*[@id]/@id')),None)
        for index,value in enumerate(chunks):
            ident='jc_'+sha256((book+'|'+str(blocks)+'|'+str(index)+'|'+value).encode()).hexdigest()[:24]
            records.append({'id':ident,'book':book,'chapter':names[0],'section':names[-1],
                'chapter_path':names,'clause_no':anchor or f'block_{blocks}','chunk_index':index,
                'text':value,'text_embed':unicodedata.normalize('NFKC',value),
                'formula':attached if index==len(chunks)-1 else [],
                'source_url':'https://jicheng.tw/tcm/book/'+quote(book,safe='')+'/index.html'+('#'+quote(anchor,safe='') if anchor else ''),
                'source_repository':'https://gitlab.com/jicheng/jc.data','source_revision':revision,
                'source_file':'pages/book/'+book+'/index.html','source_xpath':node.getroottree().getpath(node),
                'source_html_sha256':sha256(path.read_bytes()).hexdigest(),
                'preparation_method':'jc.data HTML structural parsing; not the gated tc_medical_base corpus'})
    return records,{'book':book,'records':len(records),'formula_blocks':sum(len(r['formula']) for r in records),
        'structured_formulas':sum('ingredients' in f for r in records for f in r['formula']),
        'orphan_formulas':orphans,'excluded':dict(excluded),'source_html_sha256':sha256(path.read_bytes()).hexdigest()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();root=Path(args.input);revision=json.loads((root/'revision.json').read_text())['revision']
    rows=[];reports=[]
    for path in sorted(root.glob('*/index.html')):
        result,report=parse_book(path,path.parent.name,revision);rows.extend(result);reports.append(report)
    if len(reports)!=5:raise ValueError('Expected exactly five books')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate record IDs')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'classics.jsonl').open('w',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    report={'status':'parsed_pending_content_audit','revision':revision,'records':len(rows),'books':reports,
            'original_dataset_reproduced':False,'license_statement':'https://jicheng.tw/tcm/copyright.html'}
    (out/'preparation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':report['status'],'records':len(rows),'books':[{k:v for k,v in b.items() if k not in ('orphan_formulas','source_html_sha256')}|{'standalone_formulas':len(b['orphan_formulas'])} for b in reports]},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
