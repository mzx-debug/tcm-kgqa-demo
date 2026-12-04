"""Small, real execution of the research pipeline. No synthetic backend."""
from pathlib import Path
from itertools import islice
from collections import defaultdict
import copy,json,os,random,subprocess,sys,time
from .io import read_json,write_json,write_jsonl,read_jsonl
from .data import bio_records,tcm_sd_documents,classic_documents,qa_records
from .evaluation import group_qa

def validate_config(config):
    if not config.get("allow_model_calls") or not config.get("allow_database_calls"):
        raise ValueError("real-demo requires explicit model and database access")
    if config.get("ner",{}).get("backend")!="local":
        raise ValueError("A real local NER backend is required")
    if config.get("chat",{}).get("backend") not in ("local","service"):
        raise ValueError("A real Qwen backend is required")
    if config.get("embedding",{}).get("backend")!="local":
        raise ValueError("A real BGE backend is required")
    for key in ("ner_train","ner_dev","ner_test","cases","classics","diagnosis","treatment","knowledge"):
        if not Path(os.path.expandvars(config["data"][key])).is_file():
            raise FileNotFoundError("Missing real source data: "+key)
    for section,key in (("ner","encoder_dir"),("embedding","model_dir")):
        if not Path(os.path.expandvars(config[section][key])).is_dir():
            raise FileNotFoundError("Missing local model: "+section+"."+key)
    if config["chat"]["backend"]=="local" and not Path(os.path.expandvars(config["chat"]["model_dir"])).is_dir():
        raise FileNotFoundError("Missing local Qwen model")

def sample_bio(source,target,n,seed):
    rows=list(bio_records(source));random.Random(seed).shuffle(rows);rows=rows[:n]
    with Path(target).open("w",encoding="utf-8") as stream:
        for text,mentions in rows:
            tags=["O"]*len(text)
            for m in mentions:
                for pos in range(m.start,m.end):tags[pos]=("B-" if pos==m.start else "I-")+m.label
            for char,tag in zip(text,tags):stream.write(char+"\t"+tag+"\n")
            stream.write("\n")
    return rows

def run(config,output_dir):
    validate_config(config)
    out=Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh demo output directory; existing results will not be overwritten")
    out.mkdir(parents=True,exist_ok=True);(out/"data").mkdir();(out/"logs").mkdir()
    cfg=copy.deepcopy(config);budget=cfg.get("demo",{});seed=budget.get("seed",42)
    cfg["ner"]["checkpoint_dir"]=str(out/"ner")
    cfg["graph_backend"]="neo4j";cfg["aliases_path"]=None
    cfg["call_audit_path"]=str(out/"model_calls.jsonl")
    cfg["extraction"]={"source_field_entities":True,"strategy":"candidate","verification_batch_size":8}
    cfg.setdefault("retrieval",{}).update(top_k=3,max_context_chars=1800,max_facts=8,hops=2)
    cfgpath=out/"runtime_config.json";write_json(cfgpath,cfg)
    report={"status":"running","scale":"small real-data execution","stages":[]}
    def save():write_json(out/"run_report.json",report)
    def stage(name,command):
        print("STAGE_START",name,flush=True)
        started=time.monotonic();record={"stage":name,"status":"running"};report["stages"].append(record);save()
        with (out/"logs"/(name+".log")).open("w",encoding="utf-8") as log:
            result=subprocess.run([sys.executable,"-u","-m","tcm_kgqa","--config",str(cfgpath),*command],stdout=log,stderr=subprocess.STDOUT)
        record.update(status="completed" if result.returncode==0 else "failed",seconds=round(time.monotonic()-started,2),exit_code=result.returncode);save()
        print("STAGE_END",name,record["status"],record["seconds"],flush=True)
        if result.returncode:raise RuntimeError(name+" failed; inspect "+str(out/"logs"/(name+".log")))
    try:
        from .graph import Neo4jGraph
        db=Neo4jGraph(cfg)
        try:
            rows,_,_=db.driver.execute_query("MATCH (n) RETURN count(n) AS n",database_=db.database)
            if rows[0]["n"]:raise RuntimeError("Demo requires an empty dedicated Neo4j database; refusing to touch a populated database")
        finally:db.close()
        subsets={}
        for split,default in (("train",256),("dev",32),("test",32)):
            subsets[split]=sample_bio(cfg["data"]["ner_"+split],out/"data"/(split+".txt"),budget.get("ner_"+split,default),seed)
        if any({t for t,m in subsets[a]}&{t for t,m in subsets[b]} for a,b in (("train","dev"),("train","test"),("dev","test"))):
            raise ValueError("NER split texts overlap")
        stage("train_ner",["train-ner","--train",str(out/"data/train.txt"),"--dev",str(out/"data/dev.txt"),"--output-dir",str(out/"ner")])
        stage("test_ner",["eval-ner","--input",str(out/"data/test.txt"),"--output",str(out/"ner_metrics.json")])
        rng=random.Random(seed)
        cases=[d for d in tcm_sd_documents(cfg["data"]["cases"]) if len(d.text)<=500]
        rng.shuffle(cases);cases=cases[:budget.get("cases",12)]
        grouped=defaultdict(list)
        for doc in classic_documents(cfg["data"]["classics"]):
            if len(doc.text)<=900:grouped[doc.metadata.get("book","")].append(doc)
        classics=[]
        for key,values in sorted(grouped.items()):
            rng.shuffle(values);classics.extend(values[:1])
        rest=[d for values in grouped.values() for d in values if d.id not in {x.id for x in classics}]
        rng.shuffle(rest);classics=(classics+rest)[:budget.get("classics",8)]
        if not cases or not classics:raise ValueError("Both case and classical source samples are required")
        write_jsonl(out/"data/documents.jsonl",cases+classics)
        qa=[]
        for task in ("diagnosis","treatment","knowledge"):qa.extend(qa_records(cfg["data"][task],task))
        groups=group_qa(qa);selected=[]
        for task in ("diagnosis","treatment","knowledge"):
            selected.extend([row for row in groups["test"] if row["task"]==task][:budget.get("questions_per_task",2)])
        if not selected:raise ValueError("No independent benchmark questions")
        write_jsonl(out/"data/questions.jsonl",selected)
        report["samples"]={**{k:len(v) for k,v in subsets.items()},"cases":len(cases),"classics":len(classics),"questions":len(selected)}
        report["samples"]["qa_note"]="Real benchmark questions; references are passed to scoring only."
        stage("extract_graph",["build-graph","--documents",str(out/"data/documents.jsonl"),"--output-dir",str(out/"graph")])
        stage("dense_index",["build-index","--output-dir",str(out/"graph")])
        stage("neo4j_import",["load-neo4j","--output-dir",str(out/"graph")])
        from .graph import MemoryGraph
        graph=MemoryGraph.load(out/"graph/graph.json")
        if not graph.facts:raise RuntimeError("No source-supported graph facts were constructed")
        subject=graph.facts[0].subject.name
        question="\u8bf7\u6839\u636e\u68c0\u7d22\u8bc1\u636e\u8bf4\u660e"+subject+"\u5728\u8bed\u6599\u4e2d\u7684\u5173\u8054\uff0c\u5e76\u7ed9\u51fa\u51fa\u5904\u3002"
        stage("grounded_answer",["ask","--output-dir",str(out/"graph"),"--question",question,"--mode","hybrid"])
        report["probe"]={"question":question,"benchmark_question":False,"source":"actual graph subject"}
        stage("independent_qa_evaluation",["evaluate","--output-dir",str(out/"graph"),"--questions",str(out/"data/questions.jsonl"),"--modes","llm","text","kg","hybrid"])
        calls=list(read_jsonl(out/"model_calls.jsonl"));completed=[r for r in calls if r["status"]=="completed"]
        if not any(r["task"] in ("relations","select_relations") for r in completed):
            raise RuntimeError("No real LLM relation extraction call succeeded")
        if not any(r["task"]=="answer" for r in completed):raise RuntimeError("No real LLM answer call succeeded")
        for mode in ("llm","text","kg","hybrid"):
            predictions=list(read_jsonl(out/"graph/evaluation"/mode/"predictions.jsonl"))
            if any(p.get("status") in ("error","invalid_citation") for p in predictions):
                raise RuntimeError("Evaluation generation failed in mode "+mode)
        report.update(status="completed",real_model_calls=len(completed),
                      ner_metrics=read_json(out/"ner_metrics.json"),graph=read_json(out/"graph/build_report.json"),
                      note="Execution validation only; the small graph and question sample do not support effectiveness evaluation, method comparisons, or claims of knowledge-graph benefit.")
        save();return report
    except BaseException as exc:
        report.update(status="failed",error=type(exc).__name__+": "+str(exc));save();raise
