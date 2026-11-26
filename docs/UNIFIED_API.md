# 四方法统一接口 v2：三库20类

本次交付范围：ProfRCA、直接LLM、D-Bot、RCA-Agent的输入输出接口及标签定义。未运行测试、训练、诊断或性能评测。标签数量为读取既有标注后的描述统计，不是实验结果。

## 输入

```python
from profrca import diagnose, get_root_cause_space, get_label_mapping

# 获取完整20类不启动诊断、不需要API。
space = get_root_cause_space()
# 四个方法均通过同一入口调用；以下为使用示例，本次未运行。
result = diagnose(log="case/log.txt", metrics="case/metric.csv", method="profrca")
# method: profrca / llm / dbot / rca_agent
# DBPA等仅有指标的案例：diagnose(metrics="case/metrics.csv", method="llm")
```

日志为UTF-8文本，物理行号从1开始。指标宽表为time加数值列，推荐实体|指标；沿用输入适配器支持的D-Bot长表及通用长表。CSV名字不限制，metric.csv和metrics.csv均可。CLI的--metrics与--metric是同一参数。至少提供日志或指标之一；没有日志应传None或省略，不要构造空日志文件。既有UTF-8、至少4个不同指标时刻、数值列等验证规则保留。

```sh
python -m profrca --method profrca --log case/log.txt --metric case/metric.csv --output result.json
python -m profrca --method llm --metrics case/metrics.csv --output result.json
```

运行时只传观测，不传gold、ground_truth或测试标签；不会读取相邻标注。数据缺日志时不伪造证据。CLI使用--tools按需加载已有指标工具；默认不加载Wangqing工具。未增加模型下载、训练或自动测试入口。

## 输出

schema_version为profrca.diagnosis.v2，root_cause_space_version为threebench20_v1。

| 字段 | 约定 |
|---|---|
| root_cause_space | 每次完整返回同一有序20项清单；项包含id/name/type/description；不是20项预测概率 |
| predicted_root_causes | 按方法顺序返回至多4项预测，去重；包含rank、mechanism_id、name、type、description、location等；ID必须属于上述20项 |
| evidence_logs | 真实日志证据数组，含candidate_rank/ref/line_number/text/source/verified；方法没有提供可回指原始日志的证据则为[] |
| root_causes | predicted_root_causes的兼容别名 |
| invalid_predictions | 越界或无效候选的ID及原因；不把无效ID猜成相近标签 |
| status | ok/no_prediction/error/cancelled；调用方必须检查 |
| evidence_logs_status | available或unavailable，只表示真实日志证据是否存在 |
| evidence / evidence_status | 保留旧的混合证据字段用于兼容，可能包含指标引用、模型陈述；不是evidence_logs |
| error/error_code | 执行错误；无效输入或配置仍抛出ValueError子类 |

运行失败时仍返回完整20类空间，预测和日志证据可为空。输入验证失败则抛出异常，不伪造正常结果。非法候选全部被拒且无有效预测时status=error。兼容成本、路由等诊断字段，准确率由后续外部评测负责。

证据只物化方法提供的T#日志行号，并从输入日志读取实际文字；M#指标、模板、自由文本解释和未解析引用不当成日志证据。ProfRCA默认请求每个引用模板最多3行，可通过line_refs调整；其指标工具分支通常没有日志证据。D-Bot与RCA-Agent现有适配若不提供原日志行号，则evidence_logs=[]，不增加额外LLM调用来补证据。打印的模型解释可留在兼容字段，不替代日志。

## 三库20类定义与标签统计

唯一权威文件为[threebench20.json](../threebench20.json)。三库数据为DBPA 2155例、RCAEval 732例、D-Bot固定60例，共2947例；Wangqing既不参与清单定义，也不参与统计。

统计按案例去重：同一案例映射到同一标签只计一次，复合故障可计入不同类别，所以标签合计不等于案例总数。原始标签及其数量保存在[完整JSON](THREEBENCH20_LABEL_COUNTS.json)，汇总见[CSV](THREEBENCH20_LABEL_COUNTS.csv)。运行时不会加载这些统计作为诊断提示。

| ID | 名称 | D-Bot60 | DBPA | RCAEval | 合计 |
|---|---|---:|---:|---:|---:|
| cpu_contention | CPU资源争用或饱和 | 6 | 0 | 118 | 124 |
| memory_pressure | 内存压力 | 0 | 0 | 120 | 120 |
| io_contention | 存储IO争用或饱和 | 6 | 88 | 120 | 214 |
| network_delay | 网络延迟 | 0 | 0 | 120 | 120 |
| network_loss | 网络丢包 | 0 | 0 | 119 | 119 |
| socket_exhaustion | Socket资源耗尽 | 0 | 0 | 45 | 45 |
| application_code_defect | 应用代码缺陷 | 0 | 0 | 90 | 90 |
| small_shared_buffer | 数据库共享缓冲不足 | 0 | 64 | 0 | 64 |
| lock_contention | 锁争用或锁等待 | 0 | 60 | 0 | 60 |
| missing_index | 必要索引缺失 | 16 | 340 | 0 | 356 |
| redundant_indexes | 冗余或过多索引 | 6 | 612 | 0 | 618 |
| vacuum | 数据库清理回收负载 | 0 | 282 | 0 | 282 |
| frequent_commits | 频繁或并发事务提交 | 5 | 457 | 0 | 462 |
| insert_workload | 高频或大批量插入负载 | 11 | 432 | 0 | 443 |
| workload_surge | 业务负载增加 | 0 | 192 | 0 | 192 |
| update_workload | 大量更新负载 | 16 | 0 | 0 | 16 |
| delete_workload | 大量删除负载 | 5 | 0 | 0 | 5 |
| large_data_fetch | 大数据量读取 | 0 | 0 | 0 | 0 |
| poor_join | 连接查询低效 | 6 | 0 | 0 | 6 |
| correlated_subquery | 关联子查询低效 | 0 | 0 | 0 | 0 |

归并边界：RCAEval f1-f5归到应用代码缺陷，细分标签仍保留在统计JSON；D-Bot MANY_INSERTS、LARGE_DATA_INSERT及DBPA concurrent_inserts归为插入负载，牺牲插入频率与批量大小的区分。UPDATE保留为更新负载，不强行当作锁等待；DELETE不当作vacuum。CPU与IO跨库同义合并；网络延迟、丢包、Socket耗尽分别保留。

候选空间来自三库完整标签定义，案例统计来自已确定的测试范围。D-Bot的LARGE_DATA_FETCH与CORRELATED_SUBQUERY在原生词表中存在，但固定60例没有实例，对应两个统一标签的计数为0；因此当前案例只实际覆盖18/20类，不能宣称已完成20类覆盖验证。D-Bot60例是本地重建的历史成绩匹配子集，非作者原始随机测试集。

## 算法接入与交接

四种方法接收同一完整清单，不按当前案例或数据集裁剪答案。LLM、D-Bot最终格式化及RCA-Agent候选理由均要求精确ID。保留D-Bot多专家UCT和RCA-Agent Controller/Executor流程。已有指标工具通过全量类别分数映射后再排序；未训练新模型。默认不载入Wangqing工具，显式载入不兼容工具会产生运行错误，不伪造映射。训练数据来源和正式评测由后续工作决定。

这是对v1默认空间的有意版本升级：顶层diagnose固定20类，不再接受label_space=None、mechanisms或自定义空间；CLI的--open-world会明确报错。旧30机制定义和低层profrca.pipeline.diagnose保留供显式旧协议使用，不能把它的结果声称为v2统一输出。旧的v1测试断言可能需要后续迁移；本次按要求未修改或运行测试。

请从get_root_cause_space()或结果的root_cause_space获取全量标签，不依赖旧mechanisms.MECHANISMS。外部标签转换使用get_label_mapping("dbpa"/"dbot"/"rcaeval")，不要改动原始标注。日志证据可能为空，前端应允许显示“未提供”，不得用完整日志冒充方法证据。
