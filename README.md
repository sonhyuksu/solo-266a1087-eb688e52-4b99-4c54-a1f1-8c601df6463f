# Sampler API

面向多卡训练的分布式数据加载采样服务。训练换卡（rank 名单变化）后，各卡的数据加载器能从上次完成的位置继续取样，不重不漏。还可选开启节点级样本缓存额度：各 rank 共用一笔按样本条数计的缓存配额，领取、重领、释放与重启全程有确定性规则约束。

技术栈：FastAPI + SQLite（WAL 模式），`docker compose up --build` 一键启动。

## 核心概念

| 概念 | 说明 |
| --- | --- |
| round | 一轮训练：有序且不重复的样本编号列表 + 每卡批量 + 初始 rank 名单 |
| generation | 一代 rank 名单。每次换组追加一代，记录 `base_offset`（换组时已消费的样本数） |
| step | 一步训练。第 `s` 步覆盖样本区间 `[base + s·step_size, base + (s+1)·step_size)`，`step_size = 每卡批量 × rank 数` |
| batch | 一步内按名单顺序给每个 rank 切一段 `batch_size` 的样本；末步允许短批或空批 |

关键设计：

- **确定性切分**：批次完全由 `(base_offset, step_size, batch_size, rank 序号, step)` 决定，因此同组重领必得原批、服务重启后仍可续领原批，无需为每个批次落库。
- **O(1) 换组**：换组只是插入一行新 generation（`base_offset = 已消费样本数`），不扫描剩余样本，耗时不随剩余样本数增长。旧组的未完成/预取批次自然作废——确认时携带的 generation 与当前不符即不计入。
- **乱序确认、连续推进**：确认持久化在 `confirmations` 表，进度（`completed_steps`）只跨过"全组连续收齐确认"的步，在同一事务内推进，重启不丢。
- **并发安全**：写路径走 `BEGIN IMMEDIATE` 事务串行化，确认推进、占位与换组不会互相踩。

## 节点样本缓存额度（可选）

创建轮次时给 `cache_capacity`（样本条数上限）即启用。节点上各 rank 共用这一笔额度，规则如下：

1. **领样须带 `generation` 与 `claim_id`（领取编号）**，按批次实际返回的条数占位；末步短批/空批少占/占 0。
2. **一个编号只对应一个批次**：编号一经使用即与 `(generation, step, rank)` 永久绑定。批次未释放时只能用原编号重领（返回同一批、不重复占位）；用同编号领别的批次返回 409。
3. **已释放的编号不能再占位**：释放后同编号再领返回 409，换新编号才能重新占位。
4. **同一批次只能被一个编号占用**：被占用的批次用别的编号来领返回 409，只能拿原编号重领。
5. **最早未完成步优先**：最早未完成步中"尚未确认也没有占位"的批次，其所需条数必须始终留得下；给这些批次留足空间后，其他批次才能新占位。空间不足时返回 **503（可重试，本次不占位）**，响应体含 `priority_need`、`cache_available`、`Retry-After` 头。
6. **并发不超额**：所有领取在串行事务内完成额度判定与写入，并发争抢只会得到 200（占位成功）、409（批次/编号冲突）或 503（额度不足），绝不超额。
7. **释放只按编号**：加载器把批次移出缓存后调 `POST /rounds/{id}/claims/{claim_id}/release` 归还额度；重复释放（含未知编号）无副作用，返回 `duplicate: true`。
8. **确认与换组都不释放占位**：确认一步只推进进度，占位仍占额度，必须显式释放。换组后旧编号不能再领样，**只能用于归还额度**；旧占位在释放前一直计入总额度。
9. **容量校验**：创建轮次或换组后的**任一步**放不进总容量即拒绝请求；换组失败时原组与进度原样保留。
10. **重启不变**：占位、释放状态、编号绑定全部落库，重启后仍按上述规则处理。

未设置 `cache_capacity` 时行为与原来完全一致：fetch 不需要 `generation`/`claim_id`，可任意预取、确定性重领。

## 启动

```bash
docker compose up --build
# 服务监听 8000 端口，SQLite 数据落在 named volume sampler-data 中，重启保留
```

本地开发：

```bash
pip install -r requirements-dev.txt
DB_PATH=./sampler.db uvicorn app.main:app --reload
pytest                 # 运行测试
```

## API

### 提交一轮训练

`POST /rounds`

```json
{
  "round_id": "epoch-1",          // 可选，缺省自动生成
  "samples": [101, 102, 103],     // 有序、不重复；重复返回 400
  "batch_size": 4,                // 每卡批量
  "ranks": ["w0", "w1"],          // rank 名单（顺序即分配顺序）
  "cache_capacity": 16            // 可选：节点共享缓存额度（样本条数），缺省不启用
}
```

任一步的样本数（末步按实际剩余计）超过 `cache_capacity` 时返回 400，不会创建轮次。

### 领取批次（可预取、可重领）

`POST /rounds/{round_id}/steps/{step}/fetch`

- 未启用额度：body 只需 `{"rank": "w0"}`，任意未完成步可预取，同组重领返回同一批。
- 启用额度：body 必须为 `{"rank": "w0", "generation": 0, "claim_id": "loader-uuid-7"}`。

返回该 rank 在该步的样本、当前 `generation`、本批实际占位 `reserved` 以及 `cache_used`/`cache_available`；重领已绑定编号时 `reused_claim: true`。常见状态码：

| 状态码 | 含义 |
| --- | --- |
| 200 | 新占位成功，或同编号重领原批 |
| 400 | 启用额度但缺 `generation`/`claim_id` |
| 403 | rank 不在当前组 |
| 404 | step 越界 / 轮次不存在 |
| 409 | generation 过期；编号已绑定别的批次；批次已被别的编号占用；编号已释放 |
| 503 | 额度不足（含最早未完成步优先空间不够），不占位，带 `Retry-After: 1`，可直接重试 |

### 释放占位（加载器把批次移出缓存后）

`POST /rounds/{round_id}/claims/{claim_id}/release`，无 body。幂等：重复释放或未知编号返回 200 且 `duplicate: true`、`returned_slots: 0`。换组后的旧编号也走这个端点归还额度。

### 确认一步

`POST /rounds/{round_id}/steps/{step}/confirm`，body `{"rank": "w0", "generation": 0}`

- 幂等：重复确认返回 `"duplicate": true`；
- 乱序到达也接受，但进度只连续推进；
- 旧 generation 的迟到确认返回 `{"counted": false, "reason": "stale_generation"}`，不计入进度；
- 确认**不会**释放任何缓存占位。

### 换组（提交新名单）

`PUT /rounds/{round_id}/group`，body `{"ranks": ["n0","n1","n2"], "batch_size": 8}`（`batch_size` 可选，缺省沿用）

从已完成位置重分，返回新一代的状态。已完成的轮次再换组返回 409。启用额度时，若新组任一步放不进 `cache_capacity` 也返回 409，且**原组与进度原样保留**；换组本身不释放旧占位。

### 查询进度

`GET /rounds/{round_id}` → 当前 generation、`completed_steps`、`last_completed_step`、`consumed_samples`、`remaining_samples`、`completed` 等；启用额度时额外返回 `cache_capacity`、`cache_used`、`cache_available`、`active_claims`。

## 典型交互流程

```bash
# 1. 提交一轮：25 个样本，每卡批量 4，两卡，节点缓存额度 16（样本条数）
curl -X POST localhost:8000/rounds -H 'Content-Type: application/json' -d \
  '{"round_id":"epoch-1","samples":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],"batch_size":4,"ranks":["w0","w1"],"cache_capacity":16}'

# 2. 领取（step 0：w0→[0..3]，w1→[4..7]），编号由加载器生成，预取同理
curl -X POST localhost:8000/rounds/epoch-1/steps/0/fetch -H 'Content-Type: application/json' -d \
  '{"rank":"w0","generation":0,"claim_id":"claim-7f31"}'

# 2b. 同编号重领必得原批（批次未释放前只能这样重领）
curl -X POST localhost:8000/rounds/epoch-1/steps/0/fetch -H 'Content-Type: application/json' -d \
  '{"rank":"w0","generation":0,"claim_id":"claim-7f31"}'

# 2c. 额度不足时返回 503（本次不占位），加载器释放后重试
#     {"error":"cache_quota_exhausted","retryable":true,"priority_need":8,...}

# 3. 批次训练完并移出节点缓存后，按编号归还额度（可重复调用，幂等）
curl -X POST localhost:8000/rounds/epoch-1/claims/claim-7f31/release

# 4. 确认一步（可乱序；确认不释放占位）
curl -X POST localhost:8000/rounds/epoch-1/steps/0/confirm -H 'Content-Type: application/json' -d \
  '{"rank":"w0","generation":0}'

# 5. 换卡：提交新名单，从已完成位置继续；旧编号只能用来 release 归还额度
curl -X PUT localhost:8000/rounds/epoch-1/group -H 'Content-Type: application/json' -d \
  '{"ranks":["n0","n1","n2"]}'
```

## 项目结构

```
app/
  main.py        # FastAPI 路由与核心逻辑（切分、确认推进、换组、缓存额度/占位）
  db.py          # SQLite 连接与 schema（rounds/generations/samples/confirmations/claims）
tests/
  test_sampler.py       # 基础采样、确认、换组、重启
  test_cache_quota.py   # 缓存额度、领取编号、优先级、并发、释放、重启
Dockerfile
docker-compose.yml
requirements.txt / requirements-dev.txt
```
