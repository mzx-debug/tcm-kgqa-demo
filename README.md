# 中医药知识图谱与大模型问答：真实小规模全流程 Demo

本项目用少量公开数据完整执行研究流程，实际训练和调用模型、实际写入与查询 Neo4j。规模缩小，计算环节保留。

## 运行内容

1. 获取公开 TCMNER2026、TCM-SD、MTCMB 及中医笈成五部典籍。
2. 抽取256条 NER 训练样本、32条开发样本和32条测试样本，训练 RoBERTa＋GlobalPointer。
3. 从未标注病例和典籍分别取12条、8条，使用训练得到的 NER 和真实 Qwen3-8B 抽取实体及关系。
4. 保留来源、否定与条件，归一化并生成图谱。
5. 用 BGE-M3 建立原文检索索引，写入独立 Neo4j。
6. 实际执行 Cypher 检索，调用 Qwen3-8B 生成带出处回答。
7. 用独立 MTCMB 小样本执行直接回答、文本 RAG、图谱 RAG和联合 RAG，并保存评价指标。

小规模训练的分数只用于验证流程执行情况，不作为论文正式实验结果。数据、模型权重和数据库口令不随源码发布。

## 环境与模型

Python 3.11及以上，已准备的本地模型目录：

- hfl/chinese-roberta-wwm-ext
- Qwen/Qwen3-8B
- BAAI/bge-m3

```bash
python -m pip install -e ".[ml,graph,text,data]"
python tools/fetch_demo_data.py --output data/raw
```

数据脚本只读取公开来源；经典语料由中医笈成公开 HTML 独立整理，保留版本、出处、原文及原始药量。

## 配置与运行

复制配置并修改其中的真实模型路径和数据路径：

```bash
cp configs/real_demo.example.json configs/real_demo.local.json
export DEMO_NEO4J_PASSWORD='自行设置的口令'
docker compose up -d
python -m tcm_kgqa --config configs/real_demo.local.json real-demo --output-dir outputs/run_01
```

CPU 试跑将配置中的 `device` 改为 `cpu`，并使用较小的 `demo` 抽样数量；Qwen 在 CPU 上使用 FP32。Linux 可设置 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4` 限制占用。CPU 运行同样的真实流程，生成速度需要通过本机实测判断。

Windows PowerShell 使用 `$env:DEMO_NEO4J_PASSWORD='自行设置的口令'`。代码不自动读取 .env。

默认数据库端口为18787，浏览器端口为18747。程序要求数据库为空且输出目录为新目录，以保护其他项目及已有结果。已有模型服务时可将 chat.backend 改为 service 并配置其地址；关系、问答仍真实调用该服务。

## 运行产物

- run_report.json：每个阶段的成功、失败和耗时。
- model_calls.jsonl：真实模型调用任务、状态、后端与耗时。
- data/：实际抽样的来源文本及独立评测问题。
- ner/、ner_metrics.json：本次训练的检查点和独立实体评价。
- graph/graph.json、mentions.jsonl、rejected.jsonl：图谱、识别结果和拒绝记录。
- graph/text_index/：真实 BGE 索引。
- graph/evaluation/：各问答模式的实际输出、指标及人工复核表。
- logs/：训练、抽取、入库、检索、问答与评测日志。

缺少模型、数据、依赖或服务会报错；模型生成错误会在报告中保留。程序不会用预设回答替代真实推理。

## 单项命令与测试

各阶段也可通过 `python -m tcm_kgqa --help` 查看和单独执行。运行不加载大模型的数据与入口单元检查：

```bash
python -m unittest discover -s tests -v
```

实际全流程是否通过，以真实运行的 run_report.json 和阶段日志为准，单元检查不替代真实模型联调。

## 来源

- [TCMNER2026](https://huggingface.co/datasets/TCMNER/TCMNER2026)
- [TCM-SD](https://github.com/Borororo/ZY-BERT)
- [MTCMB](https://github.com/Wayyuanyuan/MTCMB)
- [中医笈成公开源文件](https://gitlab.com/jicheng/jc.data)
- [中医笈成著作权声明](https://jicheng.tw/tcm/copyright.html)
