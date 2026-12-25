# Qwen 3.8 MTP commit 审核提示词

```text
审核 qwen-commit-archive.html 的第 <N> 项 commit：<SHA>（<时间>，<增幅>），决定是否移植到当前 multiplex。

只核对三份资料：
1. 该 SHA 的完整 diff：它实际做了什么；
2. 挑战项目当前（最新）文件中该 diff 对应的代码：该逻辑现在怎样实现；
3. 当前 multiplex 工作树（含未提交改动）：移植目标基线。

规则：
- 当前代码完整覆盖或替代该 commit 的逻辑时，用 `~~<SHA>：<主题>~~` 划掉；若只是改动、修正或扩展，则不划掉，按当前实现评估。
- 评估正确性、依赖、架构适配、维护成本和预期收益。保持 target 确定性贪婪 token、KV cache/rollback、动态批处理、prefix cache 和流式 API 正确。
- 明确是否依赖 Swift/MLXFast/Metal kernel、特定 MTP head/artifact、量化格式或固定 benchmark；性能结论须由 multiplex 正确性测试和 benchmark 验证。

用中文按此格式输出：
## <N>. <SHA> — <主题>
- Commit 做了什么：<完整 diff>
- 挑战项目当前代码：<文件:行号/函数；当前实现；无则写“无对应实现”>
- multiplex 对应位置：<文件:行号/机制；无则写“无”>
- 状态：<保留 / ~~划掉~~>
- 结论：**移植 / 有条件移植 / 不移植**
- 理由：<简明列点>
- 最小移植方案：<文件、改动边界、开关/回退；不移植写“无”>
- 验证：<token/KV/并发测试及 benchmark>
- 依赖：<无则写“无”>

最后：`<N> | <SHA> | <结论> | <状态> | <下一步>`
```
