"""Fetch public sources only; model weights are prepared separately."""
from pathlib import Path
from urllib.parse import quote
from hashlib import sha256
import argparse,json,urllib.request,time,subprocess,sys
NER_REV="b05ff09ef12303c5e3d546af5324ceeb889e3c1d"
CASE_REV="72a89518392ec28f5dc1c8ed252a6c127ca2145b"
QA_REV="faffd813c67fe012cef74277a23270d5dd6db9b8"
BOOK_REV="4e95fff6c57bad2401bff023b64c1d59caa41503"
BOOKS=["\u50b7\u5bd2\u8ad6\uff08\u5b8b\u672c\uff09","\u50b7\u5bd2\u96dc\u75c5\u8ad6\uff08\u6842\u6797\u53e4\u672c\uff09","\u91d1\u5331\u7389\u51fd\u7d93","\u91d1\u5331\u8981\u7565\u65b9\u8ad6","\u5085\u9752\u4e3b\u5973\u79d1"]
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",default="data/raw");args=p.parse_args()
 root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True);manifest=[]
 def download(relative,url):
  dest=root/relative;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():
   for attempt in range(3):
    try:
     request=urllib.request.Request(url,headers={"User-Agent":"TCM-KGQA-real-demo"})
     with urllib.request.urlopen(request,timeout=90) as response:content=response.read()
     temp=dest.with_suffix(dest.suffix+".partial");temp.write_bytes(content);temp.replace(dest);break
    except Exception:
     if attempt==2:raise
     time.sleep(1)
  manifest.append({"file":relative,"url":url,"bytes":dest.stat().st_size,"sha256":sha256(dest.read_bytes()).hexdigest()})
  print("SOURCE_READY",relative,flush=True)
 for split in ("train","dev","test"):
  download("ner/"+split+".txt","https://huggingface.co/datasets/TCMNER/TCMNER2026/resolve/"+NER_REV+"/"+split+".txt")
 download("cases/TCM_SD_train_dev.zip","https://raw.githubusercontent.com/Borororo/ZY-BERT/"+CASE_REV+"/TCM_SD_train_dev.zip")
 for name in ("TCM-Diagnosis.jsonl","TCM-FRD.jsonl","TCM-FT.jsonl"):
  download("qa/"+name,"https://raw.githubusercontent.com/Wayyuanyuan/MTCMB/"+QA_REV+"/data/"+name)
 for name in BOOKS:
  path="pages/book/"+name+"/index.html"
  download("classics/"+name+"/index.html","https://gitlab.com/api/v4/projects/6339398/repository/files/"+quote(path,safe="")+"/raw?ref="+BOOK_REV)
 (root/"classics/revision.json").write_text(json.dumps({"project":"jicheng/jc.data","revision":BOOK_REV}),encoding="utf-8")
 (root/"sources.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
 subprocess.run([sys.executable,str(Path(__file__).with_name("prepare_jicheng.py")),"--input",str(root/"classics"),"--output",str(root/"classics/prepared")],check=True)
if __name__=="__main__":main()
