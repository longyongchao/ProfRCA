# 当前接口交接

当前交接入口是[UNIFIED_API.md](UNIFIED_API.md)。顶层统一API版本为profrca.diagnosis.v2，20类版本为threebench20_v1。

- 只定义D-Bot、DBPA、RCAEval标签，不含Wangqing。
- 输入log.txt与metric.csv（路径参数，已有metrics.csv可直接使用），至少一种观测；支持缺日志。
- 输出root_cause_space完整20项、predicted_root_causes、evidence_logs（可为空），保留root_causes等兼容字段。
- 标签统计覆盖DBPA2155、RCAEval732、固定D-Bot60，总2947例。18类有实例，另2类在D-Bot完整词表中但当前60例无实例。
- 数据标签统计不等于性能测试；本次未运行测试、训练、模型调用或评测。旧v1测试尚未迁移，后续人员须自行安排验证。
- 未上传原始数据、日志、指标、密钥或新增模型；后续训练、评测、前后端集成不属于本次交付。
