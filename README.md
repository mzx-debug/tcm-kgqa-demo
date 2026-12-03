# 中医药NER、知识图谱与RAG问答 Demo

本项目依据《中医药知识图谱与大模型问答研究》实现一版可迁移的Python代码。包含真实后端适配器，但默认仅使用虚构样例和离线模拟组件。源码不会自动下载模型或数据，也不会在导入时连接模型服务、Neo4j或SSH。

## 1. 覆盖范围

| 研究环节 | 代码 |
| --- | --- |
| TCMNER2026标注读取、原文与实体跨度恢复 | tcm_kgqa/data.py |
| 中文RoBERTa＋GlobalPointer训练、保存与推理 | training.py、ner_model.py、ner.py |
| TCM-SD本地JSON/ZIP与典籍JSON/JSONL读取 | data.py |
| 七类领域语义关系、类型与方向约束 | schema.py、extraction.py |
| 方剂组成结构映射、格式规则与Qwen关系抽取 | extraction.py |
| 别名词表、可选OpenCC字形统一、BGE候选检索 | normalization.py、embedding.py |
| 分语境事实归并、多证据与否定保存 | types.py、graph.py |
| Neo4j参数化导入与一至三跳Cypher查询 | graph.py |
| BM25＋稠密检索、图文证据融合 | retrieval.py |
| Qwen本地推理或兼容Chat Completions服务 | llm.py |
| 引用检查、病例诊断/方药/知识回答 | rag.py |
| 同病例跨任务分组、字段评分、关系P/R/F1、人审导出 | evaluation.py、cli.py |

核心关系是病证关联、证候表现、辨证治法、治法用方、方证关联、方病关联和方剂组成。来源保存在断言中，不以档案连接充当主要医学关系。

## 2. 运行环境与离线模式

Python 3.11及以上。离线样例和单元测试只用标准库：

```bash
cd tcm_kgqa_demo
python -m unittest discover -s tests -v
python -m tcm_kgqa --config configs/demo.json offline-demo --output-dir outputs/demo
python -m tcm_kgqa --config configs/demo.json ask --output-dir outputs/demo --question "证候甲相关的方剂组成是什么？"
```

offline-demo中的药材乙、方剂甲等全部是虚构名称。FixtureNER是字典匹配，MockChat返回预设样例，HashEmbedder是词法哈希向量；它们仅检查数据流，不是训练后的模型或医学性能基准。默认开关禁止真实模型与数据库调用。

当前验证状态（2026-12-03）：43项回归检查通过。Prof上的RoBERTa＋GlobalPointer、BGE-M3和Qwen3-8B CUDA功能检查通过；NER正式训练及949条独立测试已完成，原11类标签严格实体F1为80.70%，归并为8类图谱实体后F1为85.39%（其中症状类F1为64.68%，召回率为54.24%），两者是不同评价口径。Neo4j病例导入已验证，关系抽取仍在试抽取核验与扩建阶段，完整问答评测尚未开展。

## 3. 在另一台设备使用真实模型

在另一台设备自行准备依赖及完整本地权重：

```bash
python -m pip install -e ".[ml,graph,text]"
```

修改configs/local.example.json中的本地路径：
- ner.encoder_dir：中文RoBERTa编码器及tokenizer目录。
- ner.checkpoint_dir：本项目训练出的NER检查点目录。
- chat.model_dir：Qwen3-8B本地目录。
- embedding.model_dir：BGE-M3本地目录。
- device：按设备填写cpu或cuda。

加载Hugging Face模型时强制local_files_only=True、trust_remote_code=False，并要求路径真实存在。不接受用远程仓库名称代替本地目录，没有在线下载回退。

## 4. NER训练与评价

输入是本地train.txt、dev.txt、test.txt，沿用原11类标签。I-X跨类型起始会规范化为新跨度，保留平面实体评价；长文本使用重叠token窗口，最终按原记录字符跨度去重和评分。

```bash
python -m tcm_kgqa --config configs/local.example.json train-ner --train data/ner/train.txt --dev data/ner/dev.txt --output-dir outputs/ner
python -m tcm_kgqa --config configs/local.example.json eval-ner --input data/ner/test.txt --output outputs/ner_test.json
```

训练产物包括tokenizer文件、encoder目录、pointer_state.pt、manifest.json和history.json。不同随机种子分别设置输出目录，避免覆盖检查点。源码包含GlobalPointer与多标签损失；真实NER检查点需要使用标注数据训练生成，正式训练产物保存在目标设备的运行目录，不附带于源码仓库。

## 5. 本地数据准备

项目不提供任何数据下载脚本。

```bash
python -m tcm_kgqa prepare-docs --kind tcm-sd --input data/TCM_SD_train_dev.zip --output data/sd_documents.jsonl
python -m tcm_kgqa prepare-docs --kind classics --input data/tcm_classics.jsonl --output data/classic_documents.jsonl
python -m tcm_kgqa prepare-docs --kind ner-source --input data/ner/train.txt --output data/ner_source_documents.jsonl
```

TCM-SD只将主诉、病情、诊查送入NER；病名和证型另存来源元数据，并可直接形成标记为source_metadata的病证关联。原文检索也能看到相同来源字段，避免图谱独占额外信息。source_metadata默认不计入关系模型P/R/F1。

tc_medical_base的formula可能是古文字符串、列表或字典。适配器保留源字段内容；只有明确的name与ingredients字符串数组才直接映射组成关系，其余按原文处理，不猜测不存在的标准药材清单。

真实语料不能使用FixtureNER构图，必须配置训练后的本地NER。A的实体测试金标不直接导入图谱。

## 6. 抽取、建图、索引与别名候选

```bash
python -m tcm_kgqa --config configs/local.example.json build-graph --documents data/sd_documents.jsonl data/classic_documents.jsonl --output-dir outputs/full
python -m tcm_kgqa --config configs/local.example.json build-index --output-dir outputs/full
python -m tcm_kgqa --config configs/local.example.json propose-aliases --output-dir outputs/full --output outputs/pending_aliases.json
```

build-graph生成graph.json、mentions.jsonl、rejected.jsonl、build_report.json，以及按配置与文档内容区分的中间检查点；同配置重跑可复用已完成抽取。

新同义候选只输出待审核列表，不自动合并。人工确认后更新examples/aliases.json并重建图谱。源码保持炮制、方剂加减、否定和病例scope；同一语义三元组在不同病例中的断言分别保留，semantic_triples与assertions分别统计。原文出现同一批实体不会直接产生医学关系。

规则只处理明确的组成栏目；涉及去药、不含、加减等文本转交上下文抽取。模型输出需满足实体候选、关系方向和原文定位检查，再接受支持性复核。大模型自查不是独立金标。


原标签与图谱类别映射中，`TCMS`是证候（`SYNDROME`），`TCMSY`是中医症状（`SYMPTOM`）。不改变检查点的11类标签顺序。

对包含明确诊断字段的病例，`extraction.source_field_entities=true`、`extraction.strategy=candidate`启用来源字段候选和合法实体对选择。字段实体与NER输出分别标记，临床原文和诊断字段分别保留证据。关系保留否定与条件，待查或疑似病名不作为确定病证关系。

## 7. Neo4j与模型服务适配

配置configs/service.example.json。设置NEO4J_PASSWORD，模型服务有认证时再设置TCM_API_KEY。源码不读取.env文件；变量需要由设备环境或容器显式注入。

```bash
export NEO4J_PASSWORD='自行设置的数据库口令'
docker compose up -d
python -m tcm_kgqa --config configs/service.example.json load-neo4j --output-dir outputs/full
python -m tcm_kgqa --config configs/service.example.json ask --output-dir outputs/full --question "某证候的文献用方及组成是什么？"
```

Windows PowerShell设置环境变量使用$env:NEO4J_PASSWORD='你的口令'。本项目没有启动任何容器或模型服务。

Neo4j导入使用专用TCMEntity、TCMDocument标签及固定白名单关系类型，不执行清库命令。数据库检索依赖同版本本地graph.json做实体链接与证据回溯，上传后保持本地文件与数据库一致。

服务后端通过配置的兼容/v1/chat/completions接口调用Qwen；本地后端使用Transformers。两种后端都必须显式启用allow_model_calls。真实Neo4j操作必须启用allow_database_calls。

## 8. 独立问答评测

```bash
python -m tcm_kgqa prepare-qa --diagnosis data/TCM-Diagnosis.jsonl --treatment data/TCM-FRD.jsonl --knowledge data/TCM-FT.jsonl --output-dir data/qa
python -m tcm_kgqa audit-overlap --documents data/sd_documents.jsonl data/classic_documents.jsonl --questions data/qa/test.jsonl --output outputs/overlap_candidates.json
python -m tcm_kgqa --config configs/service.example.json evaluate --output-dir outputs/full --questions data/qa/test.jsonl --modes llm text kg hybrid
```

相同规范化病例问题跨Diagnosis与FRD统一分组。当前分组为精确文本分组，近重复病例和跨数据集污染还需人工复核；audit-overlap输出完全包含候选，不自动删除一般医学知识。

模式分别为：直接回答、纯文本RAG、严格图谱RAG和图文联合RAG。知识检索不读取reference，只有评分程序读取参考字段。生成回答必须使用当前上下文中真实存在的引用ID。

结果包含各任务字段P/R/F1、完全匹配、字符F1、拒答与失败率，以及human_review.csv。基础字符串集合评分不能代替医学同义词审核和专家正确性评价。

关系人工金标格式使用scope、subject{name,kind}、predicate、object{name,kind}、polarity和conditions，与归一化后图谱保持同一规范：

```bash
python -m tcm_kgqa eval-relations --gold data/relation_gold.jsonl --graph outputs/full/graph.json --output outputs/relation_metrics.json
```

## 9. 代码边界

- 这是模块化研究demo，不是经过临床验证的诊疗系统。
- NER训练、测试、三类模型CUDA功能检查及Neo4j病例导入已验证；图谱关系质量与完整问答效果需独立评价。
- 图遍历返回有来源的断言，不自动推导新的因果或治疗结论；检索排序是基线实现。
- 索引采用中文BM25与精确向量检索，向量文件为本机float32格式。大规模部署可替换为FAISS或数据库向量索引。
- 配置或模型版本变化后重新构建产物；更换同路径权重时主动改变配置中的model_version，避免误用旧抽取检查点。
- 数据与模型由你在目标设备按其原发布条件准备，本仓库不附带这些资产。

## 10. 资源入口

- TCMNER2026：https://huggingface.co/datasets/TCMNER/TCMNER2026
- TCM-SD：https://github.com/Borororo/ZY-BERT
- tc_medical_base：https://huggingface.co/datasets/huckiyang/tc_medical_base
- MTCMB：https://github.com/Wayyuanyuan/MTCMB
- Qwen3-8B：https://huggingface.co/Qwen/Qwen3-8B
- 中文RoBERTa：https://huggingface.co/hfl/chinese-roberta-wwm-ext
- BGE-M3：https://huggingface.co/BAAI/bge-m3

## 11. Public upstream classical-text preparation

The separate `tools/prepare_jicheng.py` utility parses a pinned public `jicheng/jc.data` HTML snapshot. This is an independently prepared corpus, not a reproduction of the gated `tc_medical_base` files. Install the parser dependency with `python -m pip install -e ".[data]"`.

```bash
python tools/prepare_jicheng.py --input /path/to/five-book-snapshot --output /path/to/prepared
```

The input contains `revision.json` and one `<book>/index.html` per selected book. Output retains original text, chapter paths, HTML locations, source URLs, source hashes, formula text, original quantities and unresolved anonymous recipes. Automatic parsing does not establish clinical correctness. Keep attribution to https://jicheng.tw/tcm/ and check https://jicheng.tw/tcm/copyright.html and individual page notices. The processed corpus and model vectors are not included in this code repository.
