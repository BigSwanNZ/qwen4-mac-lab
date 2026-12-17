# Qwen4 Mac Lab

[长文首字实测](docs/cold-prefill.md) · [参考草稿](docs/second-cycle.md) · [调度实验](docs/follow-up.md) · [首版数据](docs/results.md) · [技术路线](ROADMAP.md) · [任务进度](https://github.com/BigSwanNZ/qwen4-mac-lab/milestones) · [English](README.md)

项目研究 Apple 芯片上的 Qwen4 单请求推理。目标是在保持权重、采样方式和主模型验证逻辑不变的条件下，缩短用户等到完整正确答案的时间。

**[整轮验证与新 Metal 内核](docs/joint-cost.md)** 让两行验证共用超连接层的 Q8 权重后，12 对确定性回答全部匹配，配对生成速度中位数提高 1.07%，总耗时减少 0.80%。首次短题反而更慢，保留原版。另测 35,598 词元长文，首字用去 13.40 秒。同步分段测量显示，专家层和门控增量网络合计占预填充时间约 59%。

**[第二条草稿与专家层耗时](docs/branch-budget.md)** 在 902 次尝试中，第二条草稿只有 87 次能多确认词元。即使计算免费，固定起点下每题局部进度的增幅中位数也只有 1.09%。回放预先算好的 40 层门控和上投影结果，每次验证节省 2.57 毫秒，低于目标所需的约 3.36 毫秒。继续保留固定深度 3。

**[稀疏注意力实测](docs/sparse-verification.md)** 合并 Metal 调用后，52 对确定性输出全部匹配。专项测试中实际启用优化的 12 对请求，配对生成速度中位数提高 1.20%，总耗时增加 0.37%。首轮慢 8.40%，重复时快 3.07%。保留现用实现。

**[草稿与回退耗时](docs/dependent-cycles.md)** 在 16 对请求中，提前算好相同的草稿后，配对生成速度中位数提高 20.68%，唯一一道自然结束的题目总耗时减少 13.26%。这个诊断需要预先跑过同一道题，不能用于新请求。提前保存全部循环状态收益也很小。

**[Metal 专家权重复用](docs/expert-reuse.md)** 将四行验证中命中同一专家的输入配对，单独回放专家层时耗时减少 2.61%。接入完整推理后，67 对确定性输出全部匹配，但六道新题正反序实测的生成速度中位数下降 0.96%，另六个完整回答的总耗时增加 2.40%。继续保留原生实现。

**[参考草稿提前停用实验](docs/reference-control.md)** 在同一引擎上测了 24 对请求。配对生成速度中位数提高 0.13%，总耗时减少 2.07%。相似代码更快，变化的数字表格仍更慢。输出全部一致，基线与候选均通过 22 项检查。保留现有设置。

**长文预填充分块保留 4,096。** 扩至 8,192 后，6 对检索请求的最终答案全部一致，总时间仅减少 0.97%。两次内部检查都发现中间结果有差异，最早观测到的位置在第二个门控增量网络。该实验方案已排除。

**连续生成相似代码时，参考草稿可以减少验证次数。** 两组新任务共 8 次请求，包含首份代码。候选引擎加参考草稿相对现用基线的配对生成速度中位数提高 17.92%，总耗时从 33.47 秒降至 29.07 秒。固定同一候选引擎后，参考草稿本身对应 11.41% 和 8.37% 的收益。8 次请求的输出都一致。频繁变化的数字表格反而变慢。[本地试用方法和完整对照](docs/second-cycle.md)包含独立运行入口、回退方法、负结果和适用范围。

**当前建议保留固定草稿深度 3。** 在一台有其他计算任务的 M3 Ultra 上，自适应策略与基线的 71 对贪心输出都一致，其中含重复题。两轮固定长度实验的配对提速中位数分别为 +0.94% 和 −3.85%。30 道短题两边都答对 23 道。样本一致无法保证所有任务质量不变。

八种调度策略首轮共核对 128 对请求，输出全部一致。最高生成提速为 2.657%，未达到 3% 的预设门槛。单独改变 Metal 投影的分块参数，固定长度组的中位变化为 −0.014%，16 次里有 8 次更快。

## 先复算，再跑模型

使用 macOS 或 Linux 上的 Python 3.11 及以上版本，以下命令无需安装模型。

```sh
git clone https://github.com/BigSwanNZ/qwen4-mac-lab.git
cd qwen4-mac-lab
python3 -B -m unittest discover -s tests -v
python3 -B verify_snapshot.py
python3 -B experiments.py
python3 -B reference_report.py
python3 -B reuse_report.py
python3 -B rollback_report.py
python3 -B joint_report.py
python3 -B branch_report.py
python3 -B sparse_report.py
python3 -B prefill_report.py
python3 -B profile_report.py evidence/verifier-trace.ndjson
```

在 Mac 上实测需自行准备 oMLX 0.8.5 和指定的 Qwen4-35B-A3B-oQ6e-mtp 权重。每个方案各加载一份模型，双进程可能需要超过 100 GiB 可用统一内存。请先核查本机模型代码，允许后分词器和模板可以执行 Python。临时目录无法阻止不可信代码访问本机资源。

```sh
mkdir -p runs
python3 -B benchmark.py --allow-model-code --suite held --variants au --policy fast-start > runs/held.jsonl
python3 -B compare.py runs/held.jsonl
```

参数和其他测试套件见[运行说明](README.md)。[旧版调度实验队列](docs/nightly.md)依次筛选八种策略，入围后核对短题、完整回答和长文检索，最后再复测速度。队列不会自动部署或上传结果。

## Metal 内核验证

[Metal 投影实验](docs/metal-tile.md)在满足形状和长度条件的单请求验证中，将量化投影每个 SIMD 组处理的列数从 4 改为 2，保留引擎对数值结果的检查。长上下文仍由原引擎执行。标准 MLX VLM 的布尔掩码实验只供独立测试，oMLX 0.8.5 在这个范围已经跳过了掩码构造。

## 研究重点

- 短输入优先拆解混合专家网络的调度、读取和加权合并。
- 长输入单独测量首字等待、稀疏注意力选取与读取开销，控制提示词内容差异。
- 分开评估引擎版本与调度器效果。完整答案、重复采样和独立机器复核均有通过要求。
- 4 位 KV 缓存实验有数值损失，仅作为独立对照，未接入模型推理。

原创代码和文档使用 [Apache-2.0](LICENSE) 许可。仓库不分发模型权重、第三方引擎或私人聊天记录。
