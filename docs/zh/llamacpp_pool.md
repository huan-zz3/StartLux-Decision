> 译自 [../llamacpp_pool.md](../llamacpp_pool.md)（2026-11-21）。两者不一致时，以英文原版为准。

# llama.cpp 进程池

状态：**已实现、已单测，并在目标机器上验收通过（2026-11-21）。** 各项决策与运维方分四轮确定；§13 与 §15 记录
两次审计，§14 记录运维方的更正及其理由。§17 记录实现覆盖了什么，§18 记录本机上的验收运行（构建、下载、实测
进程数、一致性、延迟以及注入的故障）。

## 1. 目标

在一台机器、一块 GPU（Tesla T10，15 GB）上，用一组 `llama-server` 进程服务 0.8B Instant 模型。每个进程都以
`--parallel 1` 运行，因为 Instant 读数需要整个 prompt 落在同一个 micro-batch、同一个 slot 里。所以并发来自
进程数，而不是单进程内部的批处理 —— 上限就是这张卡的能力：验收运行（§18）测得，16K 上下文下四个子进程的
prefill 总速度与一个进程大致相同，因为瓶颈在 GPU。池在此之外真正增加的是隔离：一个死掉或卡死的子进程只损失
一次调用，绝不会损失整个请求。

**业务进程就是父进程，也是运维方唯一启动的东西。** 它读取自己的 `.env`，用从该配置推导出的参数自己拉起子进程，
并在退出时（Ctrl-C 或致命错误）停掉它启动的每一个子进程。没有单独的 launcher 命令，没有第二个终端，除了业务
进程之外没有任何东西读 `.env`：子进程只收到普通 argv 与环境变量。这是父子关系，而不只是一个进程向多个目标
扇出。

```
   [the only process an operator starts]
   startlux-decide serve            reads .env, then spawns and supervises its children
   prompt rendering, token counting, per-question tasks, /pool/status
                                     |
              round robin over questions (lane()), never inside one question
              a failed call moves to another live child and pins there
        +------------+------------+------------+-- ... --+
        |            |            |                       |
   llama-server  llama-server  llama-server          llama-server
   :18081       :18082       :18083                 :1808N
   parallel 1   parallel 1   parallel 1             parallel 1
   + mmproj     + mmproj     + mmproj               + mmproj
   (child)      (child)      (child)               (child)
```

## 2. 固定决策

| # | 决策 | 取值 |
|---|---|---|
| 1 | 模型 | 仅 `StartLux-Decision-v1.1-0.8B-Instant` |
| 2 | 引擎 | 仅 llama.cpp；vLLM 与 transformers 不在范围内 |
| 3 | 量化 | **每次服务运行只用一级**；级别属于配置，默认 `Q8_0`，可选 `Q4_K_M` |
| 4 | 图片 | **必需**；每个进程都加载 `mmproj`（205 MB） |
| 5 | llama.cpp 构建 | tag `b11549` 的 CUDA 构建，加 `patches/llama.cpp` 0001–0003；Instant 需要非因果（non-causal）上下文 |
| 6 | 池大小 | 启动时增长，**一次只加一个进程，在子进程就绪后按 PID 测量它自己的显存**，直到再加一个放不下为止 |
| 7 | 代码位置 | 本项目内一个自包含子包；不修改现有引擎代码 |
| 8 | 可观测性 | 在现有业务服务端上提供一个只读状态端点 |
| 9 | 配置 | `.env`（被忽略）+ `.env.example`（提交） |
| 10 | 监督 | 崩溃的进程按退避重启，连续失败 3 次后放弃并标红 |
| 11 | 启动失败 | 第一个进程失败 → 带原因以非零码退出；后续进程失败 → 停止增长，用已起来的进程继续服务 |
| 12 | 排队 | 不设 in-flight 上限；每个请求都有超时，超时返回错误 |
| 13 | 运维 | 仅前台，无 systemd、无守护模式（研究阶段）；**由运维方启动一个进程** |
| 14 | 业务进程 | 单进程，且它是每个推理子进程的父进程 |
| 15 | 配置归属 | `.env` 属于业务进程，承载它需要的一切，包括子进程启动参数；子进程从不读它 |
| 16 | 泳道失败 | 失败的调用转到另一个存活子进程，该问题随后钉在新子进程上；只要还有存活子进程，请求就不算失败 |
| 17 | 复用 | **决定：组合。** 每个子进程都包在现有的 `LlamaCppBackend` 里；新模块只负责选道、超时、迁移与增长。llama.cpp 协议绝不复制。 |

## 3. 布局与边界

新增子包，不改 `backends/llamacpp.py` 的代码（它的文档字符串现在记录为什么 `cache_prompt` 必须保持 false）、
`launch.py`、`pipeline.py`，也不动黄金测试：

```
startlux_decide/llamacpp_pool/
    __init__.py       exports PoolConfig, LlamaCppPool
    config.py         .env parsing and validation                    (read_env_file reads; load_config is pure)
    plan.py           how many processes and on which ports         (pure, drives a start_one + free_mb callable)
    runner.py         spawning, readiness probing, restart, cleanup (owns the child processes)
    backend.py        Backend implementation over N processes       (lane(), round robin, timeouts)
    status.py         the dict behind /pool/status                  (pure)
```

**与 `LlamaCppBackend` 的关系：组合，既不继承也不复制。** `backend.py` 为每个端口构建一个 `LlamaCppBackend`，并把
`readout` / `generate` 转发给所属泳道的实例。协议细节（logit bias +100、`post_sampling_probs`、`top_k`、图片
prompt 对象）本来就在那里，并且有测试覆盖；把它们复制到第二份实现里，两者就会悄悄分叉。池自己拥有的是新增的
那部分：选择泳道、超时与负载分配。`LlamaCppBackend` 本身不改。

**`pipeline.py` 实际钉住了什么（每个问题一条泳道为什么行得通）。** `Decider._run` 每个问题恰好调用一次
`self.backend.lane()`（`pipeline.py:320`），该问题的每一次调用 —— 淘汰分组读（`:324`）、第一次 read-out
（`:334`）、思考分块（`:425`）以及思考之后的 read-out（`:341`）—— 都走同一个 `lane` 对象。所以只要池的 `lane()`
返回按问题分配的泳道（问题之间轮转），一个问题内的所有调用就都留在同一个子进程上。`req.lane`（只在 `_share` 里
设置，`pipeline.py:297`）在这里永远用不到：因为池报告 `caches_prefixes = False` 且该目录是双向的
（`pipeline.py:285`），`_share` 会提前返回，所以 `prefill` 从不被调用，`lane()` 是按问题调用而不是按请求调用。
引擎调用收到的是 `**req.kw()` —— 请求带图片时含 `media=` —— 所以泳道必须是真正的 `LlamaCppBackend`，它接受这个
参数（`llamacpp.py:162-163`）。

**池 backend 自身必须暴露什么。** 池对象处在 `Decider` 与 `/health` 能看到的位置，所以除了 `lane()` 它还必须
设置：

* `tokenizer` —— 各泳道拿到的同一个 tokenizer 对象（prompt 构建与 token 计数共用一条编码路径）；
* `context_length` —— 取自子进程的 `/props`（`default_generation_settings.n_ctx`），前提是就绪检查已确认它等于
  `LLAMACPP_CTX`；`Decider.__init__` 在它未设置时会回落到 `DEFAULT_CONTEXT`（`pipeline.py:173`），那会把思考
  预算算错；
* `reads_images = True` —— `Decider.reads_images` 与 `_images` 读的是**池**的属性（`pipeline.py:182,268`），而
  `_media_prompt` 检查的是**泳道**的（`llamacpp.py:245`），并且需要泳道的 `media_marker`；两者都来自 `start()`，
  所以每条泳道在开始服务前都要 `start()`（每道一次 `/props`）；
* `streams = False`、`caches_prefixes = False`、`prefill` = 基类的 no-op —— Instant 不思考，也不存在前缀缓存，
  pipeline 中任何东西都不得被引导成相反的想法；
* `name = "llamacpp-pool"` —— 它会出现在错误文本（"the llamacpp-pool engine of this server reads text only"，
  `pipeline.py:269`）以及 `/health` 的 `engine` 字段里；
* `describe()` —— 池的键（size、live、quant、ctx、模式 `server`）再加上泳道字段（`prompt_attention`、
  `bidir_mode`、`image_prompt`），因为 `/health` 会原样打印它（`server.py:233`）。

**泳道是可移动的指针，不是固定的子进程。** `lane()` 只在存活的子进程之间挑选，并返回一个池泳道对象；该对象把
调用转发给它当前指向的存活子进程。若调用在那里失败，池会绕开它。确切规则如下：

* **什么会触发迁移。** 只有 `BackendError`。`request_json`（`http.py:29-49`）在一次尝试后
  （池固定以 `attempts=1` 构建子进程，§5）把连接错误、超时以及除 200/400/413/422 之外的任何状态码都转成
  `BackendError` —— 所以仅凭异常，池**无法**区分"子进程死了"、"子进程超时"和"子进程在重载时回了 500"；
  它们都是同一个类，池也不试图分类。对以上全部迁移都是安全的，因为 Instant 模型的每次调用都是无状态且确定性的
  （`cache_prompt=false`、固定 prompt、read-out 不采样），答案不取决于由哪个子进程计算。
  `BackendRequestError`（422；例如 prompt 长于 `LLAMACPP_CTX`）**绝不**迁移 —— 换个子进程会同样拒绝它，
  重试只会掩盖调用方自己的错误。
* **迁到哪、迁几次。** 调用会依次尝试每一个尚未被标为 suspect 的存活子进程，**每个至多一次**，从失败的那个之后
  按轮转顺序开始。没有可依赖的传输层重试：池以 `attempts=1` 构建每个子进程，因为在固定计算预算内对同一个子进程
  重试只会烧掉预算、凭空制造 suspect，而跨子进程的迁移本身就是重试。连接层失败（reset、refused、exited）每次
  跳跃只花毫秒；某次尝试**超时**的子进程会在下一次跳跃前被标为 suspect，所以链条不会回头访问它，也没有一次跳跃
  会超过它的计算预算（`LLAMACPP_REQUEST_TIMEOUT_S`）。外层的 `LLAMACPP_SERVE_TIMEOUT_S`（包住 `decider.decide`
  的 `wait_for`，§4）约束整趟遍历，而它砍的是**请求**、绝不是子进程：最坏情况是 `子进程数 x 预算`
  （4 个 x 10 s = 40 s，落在 60 s 默认值内），池子长得更大时请求就只是在遍历中途被砍断。当所有存活子进程都失败、
  或者根本没有存活进程时，调用抛出 `BackendError`（"every live child failed" / "pool has no live processes"，
  并附上最后一次失败）→ 502（`server.py:198-200`），绝不静默等待。
* **迁移对该子进程的影响。** 一个 `BackendError` 会把该子进程标为 suspect 并立即把它排除出 `lane()` 的挑选 ——
  这就是"死掉的子进程立刻离开存活集合"在运维上的全部含义。它到底是死了还是仅仅卡住，则是 runner 的事：
  `poll()` 显示已退出 → 按退避重启（§8）；进程还活着 → 它保持 suspect 直到某次探针通过。
* **重新准入。** suspect 子进程在后台用一个**极小的 read-out**（两个字母的 prompt、很短的超时）探测，而不是用
  `/health`：在 `--parallel 1` 下，一个唯一的计算 slot 已卡死的子进程仍然会把 `/health` 回成 200。探针通过即把
  它放回存活集合，并且只要它仍是 suspect，探针就持续重复 —— 一次探针失败不会消耗掉这个子进程，下一个 tick 会
  再试。间隔是 `LLAMACPP_PROBE_INTERVAL_S`（默认 15 s，§5）：运维方用它来在"卡死子进程的排除时长"与"每个间隔
  一次极小 read-out"之间取舍，把它设为 `0` 会禁用探针（此时 suspect 子进程只能通过重启回归）。这是真实构建上的
  验证项（§11）。
* **挑选。** `lane()` 在返回句柄之前还会检查它的 `alive()`（`poll()`），所以在两次请求之间退出的子进程，绝不会
  在 runner 约 1 s 的反应窗口内被发出去 —— 否则失败的调用会成为唯一的探测器。
* **两个时钟，各有一个归属。** `LLAMACPP_REQUEST_TIMEOUT_S` 是**计算**预算：时钟从子进程真正开始计算时起算
  （调用先拿到该子进程的锁与一个 GPU 许可，两者都在计时之外），并且只有它能判子进程死。
  `LLAMACPP_SERVE_TIMEOUT_S` 是 `server.py` 里的**请求**预算：它回 504 + `Retry-After`，绝不标记子进程 ——
  排在别人的调用后面是调度事实，不是进程有病。
* **并发。** 指针移动是单个事件循环里的一次属性写入。在途工作由两件事约束。其一，一个子进程同一时刻只算一个：
  每次尝试都持有该子进程的 `asyncio.Lock`，与它唯一的 `--parallel 1` slot 对齐，于是第二个调用在 Python 里排队，
  而不是排进 llama.cpp 里，计算时钟量的也就是计算而不是排队。其二，一个池级信号量给出 `LLAMACPP_MAX_COMPUTE`
  （默认 2）个许可：一张 GPU 会时间片轮转它上面所有子进程，让四个同时算只会让每个大约慢四倍、总吞吐不变 ——
  此时固定的 10 s 预算就开始误杀健康子进程。不变量是：先锁后许可，两者都在计时之外获取；许可先于锁释放；
  任何一跳都不跨着继续持有。
  同一个问题的淘汰分组读（`pipeline.py:324`）共用它的泳道，所以现在在该子进程上**依次**执行
  （`N x 单次` 而不是 `max`）；每次失败的读仍然各自迁移，所以一个正在死亡的子进程可能为同一个问题累计多次
  `lane_moves`，迁移之后同一问题保持钉在新子进程上。
* **取消会停掉子进程，且不是判决。** `serve` 以 aiohttp 的 `handler_cancellation=True` 运行，所以客户端断开
  会取消请求 handler；504 预算也会取消它。`_gather` 取消各问题任务与在途泳道调用，它们的 aiohttp 请求关闭到
  llama-server 的 TCP 连接；llama-server 看到连接关闭（`req.is_connection_closed` ->
  `server_response_reader` 析构 -> `SERVER_TASK_TYPE_CANCEL`）并取消自己的任务。因此池立即释放泳道锁与 GPU
  许可，不保留冷却，也**不**标记子进程 suspect（不增加 `lane_moves`）。接受的失败模式是上游取消延迟：排在
  残余之后的新调用可能耗尽自己的计算预算并被标 suspect；传输后备超时为 `request_timeout_s +
  TRANSPORT_GRACE`。同一个 `PoolLane` 上的两个并发调用可能写回过期的 `_index`（指针在拿锁之前读取）；这是良性
  的，因为每次尝试使用子进程前都会重新检查 `suspect`/`alive()`。

这只有在 Instant 目录从不生成的前提下才安全：`cmd_serve` 拒绝在 Instant 目录上启用思考模式（`cli.py:196`），
pipeline 也按请求拒绝（`pipeline.py:245-246`），所以只有 `readout` 会运行。如果这个池哪天被指向一个思考目录，
一次迁移就会改变某个思考的 seed 流，钉选就必须重新变严格。

**风格约束。** 每个新模块都保留 `from __future__ import annotations`（Python 3.9），并按 `backends/*.py` 的风格
写模块 docstring —— 行为、边界、失败模式、环境变量 —— 遵循仓库约定。

## 4. 现有代码中的改动点

四处改动 —— 三处在代码里，都很小且是增量式的，外加文档：

1. `cli.py`、`build_parser`（`serve`）：新增 `--config`（默认 `.env`），把 `llamacpp-pool` 加入 `--backend` 的
   可选项，并让 `--model`、`--backend`、`--host`、`--port` 的默认值变为 `None`（"未设置"）。`None` 就是整套
   优先级机制 —— 不需要 `argparse.SUPPRESS` 之类的把戏：解析后仍是 `None` 的值表示未给出，于是从 `.env`（真实
   环境变量优先于文件，§5）填充，否则取内置默认（`vllm`、`127.0.0.1`、`8090`）。解析逻辑放在一个 helper 里，
   在 `cmd_serve` 顶部、**这四个值中任何一个首次被使用之前**调用（`load_model_folder(a.model)`，`cli.py:195`）
   —— 不放 `build_parser`，这样其它子命令（`launch-vllm`、`bench`、`eval`、`quantize` —— 各有自己的 parser）
   不受影响。要堵两个坑：来自 `.env` 的 `BACKEND` 永远不会经过 argparse 的 choices 检查，所以该 helper 要用
   同一个元组校验它 —— 未知值必须带消息退出，否则 `cmd_serve` 分发时的 `else`（`cli.py:233-234`）会静默构建
   一个 MLX backend；而 `SERVE_PORT` 在文件里是字符串，要用 argparse 所用的同一个 `int` 类型解析。`--model`
   不再是 `required=True`；`cmd_serve` 仍然拒绝没有目录的非池 backend，措辞与今天相同。格式错误的 `.env` 是
   `ConfigError` 并指明行号（§5），`cmd_serve` 像处理其它配置错误一样把它转成 `SystemExit` —— 绝不被忽略；
   显式给出但路径不存在的 `--config` 同样是错误，而默认 `.env` 缺失则可以（纯环境变量配置）。
2. `cli.py`、`cmd_serve`：一个使用该目录的 `elif` 分支。对 `llamacpp-pool`，目录（tokenizer 与
   `decision_config.json`）来自解析后的 `--model`/`MODEL_DIR`。该分支用与子进程启动相同的配置对象构建池，然后
   把它作为 backend 传下去；现有的 `finally`（`cli.py:240-242`）会停掉它 —— 池的 `close()` 是幂等的，所以应用的
   `on_cleanup`（`server.py:253-254`）和 `finally` 都可以调用它。池启动过程中出现 `SystemExit`、
   `KeyboardInterrupt` 或配置错误时不留下任何运行中的东西：`pool.start()` 会在重新抛出之前停掉它拉起的一切
   （`VLLMServers.up()` 模式，`launch.py:325-333`）。
   完全不带参数启动也必须能用：`python -m startlux_decide serve`，配一个写明 `BACKEND`、`MODEL_DIR` 和
   `LLAMACPP_*` 键的 `.env`，就能拉起池与服务端。
   其它 backend 不得改变的东西：`launch-vllm` 保留自己的 `--model` `required=True`（`cli.py:119`）且**没有**
   `--config` —— 它仍是一个纯粹的 vLLM helper，而第二个 `.env` 读取者正是决策 #15 所禁止的；`_public_options`
   （`cli.py:246-267`）不读这四个键，无需改动；vLLM 的错误消息（"the vllm backend needs --vllm-url …"，
   `cli.py:223`）得以保留，因为解析只填充 `None`。有两个后果要接受而不是去工程化绕开：`.env` 在**每次**
   `serve` 运行时都会被读取，所以工作目录里一个多余的 `.env` 也会把 `SERVE_HOST`/`SERVE_PORT`/`BACKEND` 提供给
   vllm 或 transformers 运行 —— 这就是统一施加的优先级规则，落地时文档会注明；职责也是分开的，通用 helper 只
   解析 `BACKEND`/`MODEL_DIR`/`SERVE_HOST`/`SERVE_PORT`，而池的 `load_config`（要求 `LLAMACPP_*` 键）**只在池
   分支里**运行 —— 一次带无关 `.env` 的 vllm 运行不该被要求提供 `LLAMACPP_BIN`。
3. `server.py`：`create_app` 增加一个可选参数，即只读的 `pool_status` 可调用对象；给出时会添加一条
   `GET /pool/status` 路由，决策 handler 把**`decider.decide(...)` 调用**（`server.py:195`）—— 而不是整个
   handler —— 包在 `asyncio.wait_for(..., timeout)` 里，捕获 `asyncio.TimeoutError` 并返回 504 加 `Retry-After`
   头。`error()` 不设置响应头，所以响应用 `error(...)` 构建，并在返回前加上该头。请求体读取的超时仍由 aiohttp
   负责。
4. 文档（无代码）：落地时 `engines.md` 的 llama.cpp 小节、`docs/api.md`（`/pool/status` 路由）以及 README 的
   控制项表格在同一次改动中更新 —— 这是仓库"文档跟随行为"的约定。

为什么超时只包住 `decider.decide`，以及取消做了什么：

* `_envelope`（`server.py:92-122`）在 handler 返回**之后**写访问日志与请求日志，所以计时和 504 状态在两种情况下
  都对得上。客户端断开触发取消时，它先写一条 status 499 的访问日志（字段与其它行相同），对决策 POST 再写一条
  status 499、`"response": null`、`"cancelled": true` 的请求日志（已解析的请求体保留），然后重新抛出；不产生
  响应也不打印 traceback。`serve` 以 `handler_cancellation=True` 启动应用（`cli.py`），所以关闭连接的客户端会
  取消 handler（请求体读取仍由 aiohttp 负责）。
* `_guard` 的 `finally`（`server.py:186-207`）在退出时递减 `max_inflight` —— 取消也不例外；计数是安全的。
* 超时时 `wait_for` 取消 `decide` 任务；`_gather`（`pipeline.py:143-152`）取消各问题任务，进而取消在途的泳道
  调用（它们的 aiohttp 请求关闭到 llama-server 的 TCP 连接，llama-server 随之取消任务）。请求日志以状态 504、
  无回复体记录（`request[_LOGGED]` 从未被设置）—— 这是正确而诚实的记录。
* 取消沿池展开时立即释放子进程锁与 GPU 许可，不判决子进程（无 suspect、无 `lane_moves`）；不存在冷却残余
  （§3、§8）。客户端断开与 504 预算或优雅停机取消竞态时也记为 499，这种归属是被接受的。

## 5. 配置（`.env`）

`.env` **就是业务进程的配置文件** —— 运维方启动的那一个进程读它，并据此推导一切，包括它拉起的子进程的 argv。
子进程从不读 `.env`；它们只收到普通 argv 与环境变量。同样的键也接受作为真实环境变量，且优先于文件。目前仓库里
没有任何东西解析 `.env`（只读 `os.environ`），所以 `config.py` 自带一个小解析器。

业务进程自己的设置也放在这里（`BACKEND`、`MODEL_DIR`、`SERVE_HOST`、`SERVE_PORT`），因为一次部署是"启动这一个
进程"，而不是"敲一长串命令再加一个配置文件"。优先级规则只说一次：**显式命令行值 > `.env` > 内置默认**，而一个
没有有意义默认值的键就是必需键，绝不去猜。谁校验什么由这个划分决定：CLI helper（§4）只解析四个业务键，并用
argparse 的 choices 元组校验 `BACKEND`；`load_config` 校验 `LLAMACPP_*` 键，且只在解析出的 backend 是
`llamacpp-pool` 时运行 —— 同一个 `.env` 可能带有供 vllm 运行使用的设置，而那次运行根本不该被要求提供
`LLAMACPP_BIN`。这条路径上任何位置的 `ConfigError` 都是启动失败（`SystemExit`，决策 #11），绝不是被静默忽略的
文件。

解析规则（刻意最小化，不引入新依赖）：

* 每行 `KEY=VALUE`；空行、以及首个非空白字符为 `#` 的行跳过；可选的 `export ` 前缀会被接受并去掉。
* 值会被 strip；成对的单引号或双引号会被去掉。没有 `$VAR` 展开，没有行内注释（`KEY=value # note` 会把
  `# note` 当作值的一部分 —— 注释请单独成行），没有多行值。
* 格式错误的行是 `ConfigError` 并指明行号，绝不包含值。
* `read_env_file(path) -> dict[str, str]` 只读；文件缺失可以（纯环境变量配置），非 UTF-8 是 `ConfigError`。
  `load_config(env: Mapping[str, str]) -> PoolConfig` 从不访问磁盘。

| 键 | 默认 | 含义 |
|---|---|---|
| `BACKEND` | `vllm` | 业务进程使用的 backend；本次部署为 `llamacpp-pool` |
| `MODEL_DIR` | **池必需** | 存放 tokenizer 与 `decision_config.json` 的目录（不是 GGUF）；`--model` 会覆盖它 |
| `SERVE_HOST` | `127.0.0.1` | 业务服务端绑定地址；`--host` 会覆盖它 |
| `SERVE_PORT` | `8090` | 业务服务端端口；`--port` 会覆盖它 |
| `LLAMACPP_BIN` | **必需** | 打过补丁的 CUDA 构建（`llama-server`）；`.env.example` 带有该路径 |
| `LLAMACPP_GGUF` | **必需** | 权重文件；`.env.example` 带有该路径 |
| `LLAMACPP_MMPROJ` | **必需** | 视觉塔（mmproj-*-F16.gguf，约 205 MB）；`.env.example` 带有该路径 |
| `LLAMACPP_QUANT` | **必需** | 仅作标签；会对照 GGUF 文件名校验（文件名必须包含它） |
| `LLAMACPP_CTX` | `16384` | `--ctx-size`；更长的 prompt 会被拒绝，绝不截断 |
| `LLAMACPP_BATCH` | 等于 `LLAMACPP_CTX` | `-b` 与 `-ub`；micro-batch 必须容得下最长的 prompt |
| `LLAMACPP_GPU` | 未设置 | 若设置，则作为 `CUDA_VISIBLE_DEVICES` 导出给子进程（`launch.py` 的模式），**同时**是增长规则读取空闲显存的那张卡（取其第一个索引）；不使用 `--device`（它的值是像 `CUDA0` 这样的设备名，不是索引） |
| `LLAMACPP_BASE_PORT` | `18081` | 第一个进程的端口；后续依次加 1、2、… |
| `LLAMACPP_MAX_PROCS` | `0` | 硬上限；`0` 表示"由显存决定" |
| `LLAMACPP_VRAM_RESERVE_MB` | `1024` | 留给驱动和卡上其它东西的空闲内存 |
| `LLAMACPP_READY_TIMEOUT_S` | `90` | 到此时仍未就绪的进程视为启动失败 |
| `LLAMACPP_REQUEST_TIMEOUT_S` | `10` | 单次引擎调用的**计算**预算：时钟从子进程开始计算时起算（先拿到锁与 GPU 许可），并且只有它能判子进程死（§3、§8）。这张卡约 3.7K tok/s，10 s 约合 37K prompt token —— 若把 `LLAMACPP_CTX` 提到远高于 16K，需要相应加大 |
| `LLAMACPP_SERVE_TIMEOUT_S` | `60` | 整个请求，即 `wait_for` 预算；超时返回 504 带 `Retry-After`，**不判任何子进程**。它必须覆盖最慢的可接受请求（7 个问题 x 11K token 约合 20 s 的 GPU 计算）加上排队等待 |
| `LLAMACPP_MAX_COMPUTE` | `2` | 同一时刻允许计算的子进程数上限：一张 GPU 会时间片轮转它们，所以更大的值只会让每个更慢、总吞吐不变。`1` 表示完全串行；只有多卡时才需要调大 |
| `LLAMACPP_ATTEMPTS` | `1` | 独立 `llamacpp` 后端的 `LlamaCppBackend.attempts`；池始终以 1 构建它的子进程，因为在固定计算预算内对同一子进程重试只会烧掉预算，跨子进程恢复靠泳道迁移（§3、§8） |
| `LLAMACPP_RESTART_LIMIT` | `3` | 连续失败多少次后，进程被标红并任其宕着 |
| `LLAMACPP_PROBE_INTERVAL_S` | `15` | 对 suspect 子进程做后台重新准入探测的间隔秒数；`0` 禁用探针（§3） |
| `LLAMACPP_BACKOFF_S` | `1,2,4` | 每次重启尝试前的延迟，按秒数列表解析 |
| `LLAMACPP_LOG_DIR` | **必需** | 每个进程一个日志文件；`.env.example` 带有该路径 |
| `STARTLUX_LLAMACPP_BIDIR` | `server` | 子进程**和**泳道使用的双向模式（`LlamaCppBackend` 自己读 `os.environ`，`llamacpp.py:106`）；池在两处都设置它，并拒绝任何显式配置成 `server` 以外的值（`off` 仅在显式测量覆盖时允许） |

校验错误（`ConfigError`）总是指明键名。路径类键（`LLAMACPP_BIN`、`LLAMACPP_GGUF`、`LLAMACPP_MMPROJ`、
`LLAMACPP_LOG_DIR`）**没有代码默认值**：缺失就是指明键名的错误 —— 绝不猜路径，那会静默地把运行指向另一台机器的
布局。数值键做范围检查（`LLAMACPP_CTX >= 1024`、端口 1024–65535、超时 > 0、`LLAMACPP_PROBE_INTERVAL_S >= 0`、
`BACKOFF_S` 为非空的正数列表）。除上文对 `STARTLUX_LLAMACPP_BIDIR` 的那一次赋值（在构建泳道之前完成）外，
不向进程环境写入任何东西。

优先级规则**没有按 backend 的例外**：每次 `serve` 运行都以同样方式解析 `BACKEND`、`MODEL_DIR`、`SERVE_HOST` 和
`SERVE_PORT` —— 先显式命令行值，再 `.env`，最后内置默认 —— 因为只有一个读取者和一种顺序。`LLAMACPP_*` 键在
`load_config` 内按同样顺序解析，`.env` 值让位于真实环境变量，表中内置默认最后生效。

`.gitignore` 增加 `.env`；`.env.example` 被提交，键与各键上方的中文注释块、以及本机的路径一并给出（这个文件是
运维方直接编辑的；键、值和路径保持原样，每条注释独占一行，因为解析器不会剥掉行内 `#`）。

## 6. 固定的服务端参数

每个进程都以完全相同的一组参数启动（理由见 [engines.md](engines.md) 与
[deployment.md](deployment.md)）：

```
--model $LLAMACPP_GGUF --mmproj $LLAMACPP_MMPROJ
--parallel 1 --ctx-checkpoints 0
--ctx-size $LLAMACPP_CTX -b $LLAMACPP_BATCH -ub $LLAMACPP_BATCH
--image-min-tokens 64 --image-max-tokens 1024
--host 127.0.0.1 --port <port>
-ngl 999 --no-webui --no-slots
```

`CUDA_VISIBLE_DEVICES`（来自 `LLAMACPP_GPU`）设置在子进程环境里。`STARTLUX_LLAMACPP_BIDIR=server` 设置在子进程
环境里（见 §5）。GPU 采样保持关闭（默认，`deployment.md` 第 29 行），而 `cache_prompt=false` 本来就是后端所发送
的。

**这些参数各自的验证状态。** `--parallel 1`、`--ctx-checkpoints 0`、`-b/-ub` 与图片相关参数是
`engines.md`/`deployment.md` 中实测的设置，且是承重的（没有它们，图片与双向读数会失败或掉点）；
`--override-kv qwen35.attention.causal=bool:false` 是文档化的兜底，只在下载的 GGUF 被发现不携带
`qwen35.attention.causal = false` 时使用 —— 下载的 Q8_0 文件确实携带它（`gguf_dump`：
`qwen35.attention.causal = False`、`qwen35.full_attention_interval = 4`、
`recurrent_layers = [True, True, True, False, …]`），所以兜底并不需要。`--no-webui`、`--no-slots` 和 `-ngl 999`
在**任何**项目文档里都没出现过，所以它们曾是*假设*；现在已在本次部署构建的 b11549 源码中核对
（`common/arg.cpp`：`--no-ui/--no-webui` 在 3490 行、`--no-slots` 在 3627 行、`-ngl/--gpu-layers` 在 2802 行、
`--ctx-checkpoints` 在 1701 行、`--image-min-tokens`/`--image-max-tokens` 在 2641/2648 行），且打过补丁的服务端
`/props` 恰好暴露下面那些门禁字段（`tools/server/server-context.cpp`：`modalities.vision`、`media_marker`、
`mtmd_prompt_whole_when_non_causal`）。未知参数会让 llama-server 立即退出，所以第一次启动就证明了构建，而不只是
源码。

**就绪判定（如何把慢加载与死掉或坏掉的子进程区分开）。** `/health` 200 表示模型已加载（在此之前它会回 503
"loading model"），但对多模态投影器或非因果上下文只字未提。所以就绪判定是：

1. 每 1 s 轮询一次 `GET /health`，直到 200 或 `LLAMACPP_READY_TIMEOUT_S`；如果在此之前子进程的 `poll()` 显示它
   已退出，则**立即**判为启动失败，附带退出码与最后约 20 行日志 —— 不会等超时走完（`VLLMServers.wait_ready`
   模式，`launch.py:273-289`）；
2. 然后请求一次 `GET /props`，只有当它报告 `modalities.vision = true`（图片是必需的）、
   `default_generation_settings.n_ctx == LLAMACPP_CTX`、存在 `media_marker`，以及
   `mtmd_prompt_whole_when_non_causal = true` 时，子进程才算就绪。最后一项是**必需而非仅警告**：由于图片必选
   且是 Instant 模型，缺少 patch 0003 的子进程会把图片 prompt 分成三个 micro-batch 来服务 —— `LlamaCppBackend`
   对此只发出 `RuntimeWarning`（`llamacpp.py:137-141`），而池会直接拒绝这个子进程，因此缺 patch 0003 的构建会在
   启动时大声失败，而不是静默地掉点。

如果某个端口在池启动任何东西之前就已经有应答，那就是上一次运行遗留的 `llama-server`，可能用的是别的模型或上下文
—— 连上去就会静默地给出错误答案。这样的端口绝不使用：第一个进程会带端口号中止；后续进程则以
`growth_stopped: "port busy"` 停止增长。运维方去杀掉遗留进程；池不动它。

**shell 里导出了代理时，启动要带 `no_proxy`。** 就绪检查（`/health`、`/props`）与探针 read-out 都是对
`127.0.0.1` 的普通 `urllib` 调用，而 `urllib` 会把每个请求（包括回环）都发给 shell 导出的 `http_proxy`。设了代理
却没有 `no_proxy` 时，代理会用 502 应答这个回环请求，于是明明已经在监听的子进程被报成
`no /health answer within N s`，池拒绝启动。子进程本身与 lane 流量（aiohttp）不受影响，只有标准库的探测会中招。
这是代理配置问题、不是池的设置，修复应该在 shell 里：

```bash
no_proxy=127.0.0.1,localhost,::1 python -m startlux_decide serve
```

（在 shell profile 里加 `no_proxy` 同样有效。不要用"给服务导出代理"的方式去绕。）

## 7. 增长池子

`plan.py` 的"纯"在于它自己不做 I/O：它驱动一个 `start_one` 可调用对象与一个 `free_mb` 可调用对象（子进程归
runner 所有）。各子进程是相同的（同样的参数、同样的 GGUF），所以一个子进程实测的开销就是每个子进程的开销：

```
start process 1                       # any failure here is fatal: config, path, build or port is wrong
wait until it is ready (§6)
costs = []
while max_procs == 0 or len(procs) < max_procs:
    free = free_mb()
    if costs and free - reserve_mb < 1.2 * max(costs):
        break                                  # the next process would not fit
    start process len(procs)+1 on base_port + len(procs)
    if it fails to become ready:
        stop growing; record its exit code, its log tail and the reason (see below)
    costs.append(vram_of(new child's pid))     # its own VRAM, measured once, after readiness
```

* `free_mb()` —— `LLAMACPP_GPU` 指定的那张卡（取其第一个索引）的空闲内存；未设置时读第一张可见卡。数值即
  `nvidia-smi --query-gpu=index,memory.free` 报告的（总量减去所有计算应用）：由它决定"放得下还是放不下"，所以
  卡上的其它东西（驱动、其它任务）会被自动计入。配置的索引在 `nvidia-smi` 输出里不存在时直接报错，不会回退到
  GPU 0。
* `vram_of(pid)` —— `nvidia-smi --query-compute-apps=pid,used_memory`：**子进程自己的**分配量。这取代了草稿里的
  "全局空闲内存的上次测量增量"，后者把子进程的开销与卡上无关进程的波动（以及驱动自身的漂移）混在一起。按 PID
  统计是同一个数字但没有噪声；全局增量只保留为驱动不报告 PID 时的兜底。子进程是相同的，所以 `max(costs)` ≈
  单个实测开销；`max` 再乘 1.2 的余量，用于吸收两个本应相同的子进程之间分配器与 KV 缓冲的抖动。不需要对第一个
  子进程的开销做 `estimate_from(...)`：循环在第一个子进程就绪后立刻测量它自己的显存，所以第二次判断用的已经是
  真实数字。
* 第一个之后的启动失败会停止增长，但**不会自动等同于"显存不够了"**：记录的原因会区分形似 OOM 的日志尾部
  （CUDA out of memory / failed to allocate）与其它原因（崩溃、参数错误、端口占用）。原因会写进
  `/pool/status` 的 `growth_stopped`；只有 OOM 情形才标为 `vram`。这既保留了"直到显存耗尽"的语义，又不会把构建
  或配置缺陷伪装成卡满。

**在目标机器上的实测**（§18）：16K 上下文对 Q8_0（每子进程 2,944 MiB）和 Q4_K_M（2,676 MiB）都只放得下 **4**
个子进程；8K 上下文放得下 6 个（Q8_0，1,952 MiB）和 8 个（Q4_K_M，1,684 MiB）。运行前 9–10 / 12–13 的估计是错的，
因为每个子进程的成本主要由 16K 计算缓冲而非权重决定。这些数字来自验收运行并记录在文档中，代码中不做断言。

## 8. 失败策略

| 事件 | 行为 | 可见形式 |
|---|---|---|
| 第一个进程启动失败 | `SystemExit`，停掉子进程，原因包含最后 20 行日志 | 进程退出码 1 |
| 后续进程启动失败 | 停止增长，保留其余进程；记录原因（OOM 或其他，§7） | `started: n` 低于增长本可达到的值，`growth_stopped: reason` |
| 目标端口已被占用 | 绝不连接已存在的监听者；第一个进程：中止，后续：停止增长 | `growth_stopped: "port busy"` 或退出码 1 |
| 服务过程中进程崩溃 | 按 1/2/4 s 退避重启；重启按泳道串行，绝不同时启动两个 | `restarts` 计数器，`state: "restarting"` |
| 连续 3 次失败 | 任其宕着，不再重试 | `/pool/status` 中 `state: "failed"` |
| 引擎调用超过它的计算预算（`LLAMACPP_REQUEST_TIMEOUT_S`） | 子进程被标为 suspect，调用迁移到下一个存活子进程（§3）；只有当所有存活子进程都试过或一个不剩时才以 502 失败。预算从子进程开始计算时起算，所以排队永远不会触发它 | 带 URL 与耗时的日志行；`lane_moves` 上升 |
| 请求期间子进程退出 | 调用失败一次；泳道把该子进程标为 suspect，把问题迁到另一个存活子进程并在那里重试，所以只要还有存活子进程，请求就不会失败。答案不变：这些调用是无状态且确定性的。suspect 子进程立刻退出挑选（且 `alive()` 会跳过它，§3），所以它重启期间新问题不会到达它 | `/pool/status` 中的 `lane_moves` 计数器，一行同时写下两个端口的日志 |
| 重启与在途调用竞争 | 只要还有其它存活子进程就没有 502：泳道迁移并**留在**新子进程上直到该问题结束（钉选跟随迁移） | 死亡子进程上的 `restarts`，池上的 `lane_moves` |
| 子进程卡死（在监听，不应答） | 直到某次调用在它上面超时才暴露（最多一个调用方付出 `LLAMACPP_REQUEST_TIMEOUT_S` 延迟）；随后标 suspect + 后台探针（§3）；某次探针 read-out 通过后回到存活集合 | 其端口上的超时与 `lane_moves` |
| 重启后的子进程 | 只有在通过与启动时相同的就绪门禁（`/health` + `/props`，§6）后才重新进入存活集合 | `/pool/status` 中状态回到 `live` |
| 没有存活子进程，或每个存活子进程都调用失败 | `BackendError` → 502（"every live child failed" / "pool has no live processes"）；绝不由死掉或半加载的子进程应答请求，也没有任何请求在静默等待 | 502 |
| 整个请求超过 `LLAMACPP_SERVE_TIMEOUT_S` | 504 带 `Retry-After`；**不判任何子进程** —— 请求只是耗尽了墙钟时间，这不说明某个子进程有病。取消会关闭上游连接，llama-server 随之停止任务；池立即释放锁与 GPU 许可（§3） | 访问日志行 |
| 调用被 504 或客户端取消 | 立即释放泳道锁与 GPU 许可；不是 suspect，不增加 `lane_moves`，无冷却；客户端断连记 499（访问日志与带 `"cancelled": true` 的请求日志） | 504 请求日志行，或客户端断连的 499 访问/请求日志行；无 suspect、无 `lane_moves` |
| prompt 长于 `LLAMACPP_CTX` | llama-server 拒绝；请求得到 422 与其原因 | `BackendRequestError` 路径 |
| 增长或服务期间按下 Ctrl-C | `pool.start()` 对任何异常的自身清理，加上 `cmd_serve` 的 `finally`：向每个子进程发 SIGINT，等 5 s，其余的 SIGKILL | GPU 上不留下任何东西 |

runner 究竟如何发现崩溃：runner 里有一个监督任务，大约每秒 tick 一次，对每个子进程调用 `poll()`
（`VLLMServers.wait_ready` 模式，`launch.py:273-289`）；已退出的子进程被标为排除并按退避重启，重启按泳道串行。
没有每子进程线程，也没有别的轮询者；请求失败与挑选时的 `alive()`（§3）覆盖其余情况。

不设掩盖失败的兜底：0 个存活进程的池会用 502 拒绝请求（"the pool has no live processes"），而不是假装；
`lane()` 绝不返回已死或正在重启的子进程。

## 9. 可观测性

`GET /pool/status`（只读）。与 `/health` 不同，它**不是**公开的：`/health` 对没有 key 的调用方隐藏引擎细节
（`server.py:227-229`），而端口、PID 和显存恰恰就是这类细节 —— 所以配置了 API key 时，`/pool/status` 需要一个；
没有配置 key 时，它像 `/health` 一样开放。

```json
{
  "quant": "Q8_0", "ctx": 16384, "size": 10, "live": 9, "max_compute": 2,
  "growth_stopped": "vram", "vram_free_mb": 812, "lane_moves": 2,
  "processes": [
    {"port": 18081, "pid": 4242, "state": "live", "suspect": false, "restarts": 0, "uptime_s": 512},
    {"port": 18087, "pid": 4301, "state": "failed", "suspect": false, "restarts": 3, "uptime_s": 0},
    {"port": 18088, "pid": 4302, "state": "live", "suspect": true, "restarts": 0, "uptime_s": 64}
  ]
}
```

`state` 是 `live`、`restarting`、`failed` 之一。`suspect` 是另一个独立事实，不是第四种状态：进程还活着，但某次
调用在它上面失败，而探针尚未通过，所以 `lane()` 会绕开它，它也不被计入 `live`（`live` 统计的是**可用**子进程，
§9 的"现在有多少可用"；§11 第 7 步依赖这一点可见）。把两者分开意味着：一个 suspect 子进程随后退出时仍会变成
`restarting`/`failed`，而不会丢掉它被排除的原因。`lane_moves` 统计的是被迁移的**调用**数，而不是问题数：一个
淘汰分组撞上濒死的子进程，可能为同一个问题迁移多次调用（§3）。这是运维方用来区分"个别子进程不稳"与"整台机器
要垮了"的数字 —— 而某个端口上同时出现超时与 `lane_moves`，就是卡死子进程的样子。

没有 `planned` 大小：增长是自适应的，所以字段是已启动的大小与增长停止的原因。`vram_free_mb` 是该端点每个请求
一次 `nvidia-smi` 调用；每个子进程的数字不在这里重新测量（它们在增长时测量过一次，§7）。`max_compute` 是
"同一时刻最多几个子进程在算"的配置上限（§3）：它解释了为什么 `live` 大于在途问题数时，请求仍可能需要等待。

`/health` 保持现状；池不往那里加任何东西。

## 10. 测试计划（TDD）

接缝，按它们将被构建的顺序排列。每个都是新子包的公开边界；每一项是一个 red → green 切片，且没有测试伸手进
模块内部。

| 接缝 | 签名 | 它钉住了什么 | 它看不到什么 |
|---|---|---|---|
| S1 config | `read_env_file(path) -> dict`；`load_config(env: Mapping[str, str]) -> PoolConfig` | 默认值、覆盖（真实环境变量优先）、引号规则、缺失必需路径 → 带键名的 `ConfigError`、`BACKOFF_S` 解析 | 路径在磁盘上是否存在 |
| S2 plan | `grow(config, free_mb: Callable[[], int], start_one: Callable[[], LaneHandle]) -> GrowthResult` | 端口序列、停止规则（预留、1.2 × 最大开销、上限）、第一个失败致命 vs 后续失败停止、记录 `growth_stopped` 原因 | 真实显存行为 |
| S3 backend | `LlamaCppPool(readout/generate)`、`.lane()`；构造函数接受 `transport_factory: Callable[[str], Transport]`；每个子进程句柄暴露 `alive()` | 按问题轮转、同一问题的所有调用走同一个 URL、失败的调用沿有界链迁移（每个存活非 suspect 子进程至多一次）且问题保持钉选、`BackendRequestError` 绝不迁移、`alive() == False` 的句柄绝不被挑选、链条耗尽抛 `BackendError` | 引擎的协议细节（委托给 `LlamaCppBackend`）、runner 的探针循环 |
| S4 runner | `Pool.start()` / `.stop()` / `.status()` | 拉起 N 个假服务端、就绪（health + `/props` 门禁：一个能应答 `/health` 却缺少 vision/patch-0003 字段的假进程算启动失败）、退避重启、3 次后放弃、SIGINT 清理、拒绝已存在的监听者、卡死的假进程（接受连接但永不应答）在一次超时调用后被排除、探针 read-out 通过后重新准入 | 真实构建的 flag 正确性（验收运行） |
| S5 status | `pool_status(pool) -> dict` | 语义而非仅仅形状：杀掉一个子进程会翻转 `live` 及其条目为 `restarting`/`failed`；`growth_stopped` 原因会浮现 | 真实 GPU 数字 |
| S6 server | 用挂起的 backend 对 `create_app(..., pool_status=...)` 发 `POST /v1/systemone` | `asyncio.TimeoutError` → 504 带 `Retry-After`（而不是从 `_envelope` 出来的 500）、`max_inflight` 回到 0、访问/请求日志行仍写出、`/pool/status` 可达且受 key 门禁 | 真实子进程的行为 |

为什么接缝长这样：

* S2 的 `start_one` 正是"第一个失败致命 vs 后续失败停止"可测的原因 —— 一个只接收 `config` 与 `free_mb` 的计划
  函数无法表达失败的启动，草案里 S2 的签名钉不住这个行为；那会与实现耦合。
* S3 需要 `transport_factory`，因为 `LlamaCppBackend` 本来就接受 `transport`（`llamacpp.py:104-115`）；没有按
  泳道注入它的办法，轮转测试就得用真实 HTTP 服务端。测试用的 transport 记录每次调用的 URL，这就是在没有进程
  的情况下"同一问题的所有调用都在同一个子进程上"的含义。
* S5 的危险在于同义反复（代码断言自己产出的 JSON 形状）；它改为钉住状态转移。
* S6 在草案中不存在，而真实 bug 会从这里溜过去：一个 `TimeoutError` 从 `_envelope` 逃逸成 500
  （`server.py:84-87`），或者 inflight 泄漏。它沿用现有 `tests/test_server.py` 的模式
  （`TestClient`/`TestServer`、会抛错或挂起的假 backend）。

* S3 的迁移链需要测试自身钉住它的界："换一个子进程"如果没有"每个子进程至多一次"，会在系统性失败上无界循环或
  等待；而"所有子进程都失败 → 502"如果不断言每个存活子进程恰好收到一次尝试，就无法测试。
* S4 的卡死假进程是排除/探针规则（§3）的钉住对象 —— 仅靠 `/health` 看不到卡死的 `--parallel 1` slot，所以假
  进程必须接受连接且永不应答。

S4 的假服务端是一些很小的 Python 脚本（回一个 `/health`、提供 `/props` JSON、睡眠、被要求时退出），与
`tests/fake_vllm.py` 类似但小得多；不需要模型、GPU，也不需要 localhost 之外的网络。

垂直切片，各自一个循环：

1. S1 默认值与校验（引号、`BACKOFF_S`、`BACKEND`/`MODEL_DIR`/`SERVE_*`，以及命令行 > `.env` > 默认的优先级）。
2. S2 单个进程与端口序列。
3. S2 停止规则：空闲显存保持高位 → 继续增长；低于预留 → 停止；遵守上限。
4. S2 第一个失败致命；后续失败停止增长并记录原因。
5. S3 一个地址，一次 read-out 通过，`lane()` 在多次调用间保持稳定。
6. S3 两个地址，`lane()` 把一个问题钉在一个 URL 上。
7. S3 一个死地址：调用迁到存活子进程，`lane_moves` 变为 1，该问题的下一次调用直接去新 URL，不再有一次失败
   尝试。
8. S3 `BackendRequestError` 绝不迁到另一个子进程；在**每个**存活子进程上都失败的调用抛 `BackendError`，且每个
   存活子进程恰好收到一次尝试；没有存活泳道时抛 `BackendError`。
9. S3 `alive()` 为 `False` 的句柄绝不被 `lane()` 挑选 —— 在两次请求之间退出的子进程不产生失败调用。
10. S4 启动两个假服务端并报告 `live: 2`。
11. S4 一个能应答 `/health` 但过不了 `/props` 门禁的假进程 → 带原因的启动失败。
12. S4 杀掉一个子进程：它立刻离开 `live`，出现 `restarts: 1`，在途问题迁移。
13. S4 卡死的假进程（接受连接、永不应答）：调用超时，该子进程被排除出挑选，一次通过的探针 read-out 将它
    重新准入。
14. S4 三次失败 → `state: "failed"`，没有第四次尝试。
15. S5 上述 kill 之后的状态语义（含 `lane_moves`）。
16. S6 服务端：挂起的 backend → 504 + `Retry-After`，inflight 0；`/pool/status` 受门禁。
17. `cmd_serve` 分支：无参数启动，`.env` 指定 `BACKEND` 与 `MODEL_DIR`，且显式 `--port` 胜过同一 `.env` 里的
    `SERVE_PORT`，池类在 `cli` 模块边界处打补丁（一个集成切片；验收运行端到端覆盖它）。

现有套件必须保持全绿（`python3 -m unittest -v`），新测试加进它（`tests/test_llamacpp_pool.py`），S1、S2、S4、
S5 仅用标准库（runner 用 `urllib` 探测，与 `launch.py` 一样）；S3 与 S6 需要 `aiohttp`（泳道会话、
`TestClient`）。

## 11. 验收运行（手动，在本机）

**2026-11-21 运行；结果见 §18。** 按原文记录的步骤：

1. 构建：`git clone --depth 1 -b b11549`，应用三个补丁，`cmake -DGGML_CUDA=ON`，构建 `llama-server`；记录构建
   接受 `--no-webui` / `--no-slots` / `-ngl` 中的哪些（§6）。
2. 从 ModelScope 的 `-GGUF` 仓库把两个 GGUF 与 mmproj 下载到 `/mnt/largefiles`；确认 GGUF 带有
   `qwen35.attention.causal = false`（否则就绪 `/props` 门禁会拒绝该子进程，而
   `--override-kv qwen35.attention.causal=bool:false` 是文档化的补救手段，不是默认）。
3. **不带任何参数**运行 `python -m startlux_decide serve`（`.env` 指定 `BACKEND`、`MODEL_DIR` 与 `LLAMACPP_*`
   键），前台运行；`/pool/status` 报告池状态，Ctrl-C 后 GPU 上不留任何子进程。shell 导出了代理时前面加
   `no_proxy=127.0.0.1,localhost,::1`（§6）：就绪探测是对回环的 `urllib` 调用，`urllib` 会把它们发给代理。
4. 一个文本问题：答案与同一 prompt 上单进程 `--backend llamacpp` 的结果一致。
5. 一个图片问题：与单进程运行得到相同首选项；启动日志不出现 "separate micro-batches" 警告，`/pool/status`
   显示每个子进程都通过了 `/props` 门禁。
6. 在请求在途时 `kill -9` 一个子进程：请求仍在另一个子进程上成功，`lane_moves` 增加 1，`/pool/status` 显示
   被杀子进程立刻离开 `live` 并以 `restarts: 1` 回归。
7. 在请求在途时 `kill -STOP` 一个子进程（卡死：在监听，不应答）：请求仍然成功，`lane_moves` 上升，
   `/pool/status` 显示该子进程被排除出存活集合；随后 `kill -CONT` 通过探针把它带回来（状态重新 `live`）。真实
   构建上的验证项：探针 read-out 是否真能发现卡死的 slot，以及一个仅仅变慢的子进程被排除的时长在实践中是
   多久。
8. 取消一个长请求（客户端断开），随即向路由到同一子进程的短请求发问：因为关闭上游连接会让 llama-server 取消
   slot、池立即释放锁与 GPU 许可（§3），它会很快应答。
9. 用 `LLAMACPP_QUANT=Q4_K_M` 重启：进程数多于 Q8_0。
10. 在本页记录实测的每子进程显存（按 PID）、进程数、首 token 延迟与峰值显存。

## 12. 未决风险

* **CUDA 12.9 对 b11549 tag**：**已解决。** 只要设置 `-DCMAKE_CUDA_ARCHITECTURES=75`（默认的十种架构列表会
  让构建白白慢 ~4×）并且 `-DLLAMA_USE_PREBUILT_UI=OFF` 阻止构建去从 Hugging Face bucket 拉取 web UI，它就能
  用 CUDA 12.9.86 构建（§18）。
* **`-ub` 等于 `LLAMACPP_BATCH`**：在 16K 下每个进程要付出很大的计算缓冲；**已由测量解决**（§18）：16K 放得
  下 4 个子进程，8K 放得下 6 个（Q8_0）或 8 个（Q4_K_M）。16K 仍是默认；降到 8K 是换取更大池的文档化权衡。
* **T10 没有 bf16**：构建不得启用 BF16 加速；fp16 没问题。
* **patch 0003 是承重的**（见 §6 就绪检查）：图片是必需项时，`/props` 缺少
  `mtmd_prompt_whole_when_non_causal` 的构建在此方案下根本无法服务。如果运维方仍想要可用的降级拆分模式
  （警告而不是拒绝），那是实现前就要做的决定。
* **组合，已决定**（§3）：每条泳道都包住 `LlamaCppBackend`，所以 llama.cpp 协议只有一份实现。后果被接受：
  这个池继承那个引擎的行为，无法悄悄偏离 —— 这正是目的。
* **上游取消延迟会伤害下一次调用**：池现在信任 llama-server 在连接关闭时取消任务，并立即释放锁与 GPU 许可
  （§3）。如果某个构建延迟取消，排在残余后的调用可能耗尽自己的计算预算并被标 suspect；传输后备超时为一个预算
  加 `TRANSPORT_GRACE`。
* **卡死的子进程在被调用撞上之前不可见**：一个 `--parallel 1` slot 挂起时 `/health` 仍是 200，所以最多要花掉
  一个调用方 `LLAMACPP_REQUEST_TIMEOUT_S` 的延迟才能发现（§3、§8）。研究阶段接受；可见症状是该端口上的超时与
  `lane_moves`。
* **淘汰分组读会在该问题的泳道上依次执行**：每子进程一把锁让它们一个接一个跑（`N x 单次` 而不是 `max`），
  所以宽问题的首轮要花 N 个预算；`LLAMACPP_SERVE_TIMEOUT_S` 约束整个请求。把一个问题分组摊到多个子进程会破坏
  pipeline 依赖的钉选，因此接受而非修复。
* **10 s 计算预算与这张卡看到的 prompt 体量绑定**：约 3.7K tok/s x 10 s 约合 37K token，是 16K 上下文的约 2.3 倍，
  今天安全 —— 但若 `LLAMACPP_CTX` 远高于 16K，每次调用都会超时并开始误杀健康子进程。这个键就是旋钮，没有
  推导出来的默认值。
* **迁移链可能超出请求预算**：`子进程数 x 预算`（4 x 10 s = 40 s）落在 60 s 默认值内，但池子长到约 6 个以上时，
  遍历会被 504 从中间砍断。这是设计形态（504、不误杀），也是两个时钟必须分开的原因。
* **探针绕过锁与许可**：runner 的重新准入 read-out 直连子进程，所以它可能排在一个被迁移的调用后面，从而丢掉
  自己的 5 s 上限。后果很轻：子进程只是再 suspect 一个探针间隔，而不是立刻回归。

## 13. 审计修订

第一次审计。此轮记录 —— 当后续修订（§14、§15）改变某一条的行为时，该条作为历史保留，后续章节才是当前策略。

1. §3 —— 补充了 `pipeline.py` 的行级证据，证明 `lane()` 每个问题只调用一次，且该问题的每次调用（淘汰分组读、
   第一次 read-out、思考分块、思考后 read-out）都走同一条泳道（`:320`、`:324`、`:334`、`:341`、`:425`），并
   证明 `req.lane`/`_share` 是不起作用的，因为池在双向目录上报告 `caches_prefixes = False`（`:285`）。组合的
   论断现在建立在被引用的行上，而不是一句断言。
2. §3 —— 补充了 pipeline 与 `/health` 会读的池级属性：`tokenizer`（与各泳道同一个对象）、来自子进程
   `/props` 的 `context_length`（`pipeline.py:173` —— 未设置会回落到 `DEFAULT_CONTEXT` 并把思考预算算错）、
   `reads_images = True`（在池上于 `pipeline.py:182,268` 读取，但在每条泳道上于 `llamacpp.py:245` 读取，
   所以两者都要设置且泳道必须 `start()`）、`streams`/`caches_prefixes` 为 False、`name`，以及 `describe()`
   的形状。
3. §3 —— `lane()` 只挑选存活泳道；没有存活泳道 → `BackendError` → 502。若轮转返回一个已死或正在重启的
   子进程，就会把一个崩溃的进程变成其它健康问题上的失败。
4. §3/§10 —— 从池的接口面上删掉了 `prefill`：基类方法是 no-op（`base.py:99-100`），且从不会被调用
   （`pipeline.py:285`）；列出来只会招来一个没人调用的实现。
5. §3 —— 补充风格约束：`from __future__ import annotations`（Python 3.9）以及像 `backends/*.py` 那样写模块
   docstring —— 这是草案没提到的仓库硬约束。
6. §4 —— `pool.start()` 必须对任何异常在重新抛出之前停掉它启动的一切（`VLLMServers.up()` 模式，
   `launch.py:325-333`）；补上了草案中无人负责的"增长期间 Ctrl-C"漏洞。
7. §4 —— 请求超时被精确规定：`asyncio.wait_for` 包住 `decider.decide(...)` 调用（`server.py:195`），
   而不是整个 handler；捕获 `asyncio.TimeoutError` 并转成带 `Retry-After` 的 504（未转换的会从 `_envelope`
   变成 500，`server.py:84-87`）；补充了取消分析（`_gather`、`max_inflight` 的 finally、状态 504 且无回复的
   请求日志记录）。
8. §4 —— 补充了第四个触点（文档：`engines.md`、`docs/api.md`、README 表格）：仓库的惯例是文档跟随行为，而
   `/pool/status` 是一条新的公开路由。
9. §5 —— 删除了 `SERVE_MODEL_DIR`、`SERVE_HOST`/`SERVE_PORT`：它们与 `--model`/`--host`/`--port` 重复
   （`cli.py:61-64`），会为同一设置制造第二个真相来源。
10. §5 —— 路径键（`LLAMACPP_BIN`、`LLAMACPP_GGUF`、`LLAMACPP_MMPROJ`、`LLAMACPP_LOG_DIR`）没有代码默认值；
    缺失即抛带键名的 `ConfigError`。草案的表格把机器路径列为默认值，那正是绝不应存在的"猜测路径"回落。
11. §5 —— 写下了精确的 `.env` 解析规则（引号、不展开、无行内注释、报错带行号、文件缺失可接受、
    `read_env_file`/`load_config` 拆分）：今天仓库里没有任何东西解析 `.env`，所以优先级与失败规则必须被规定，
    而不能靠暗示。
12. §5 —— `LLAMACPP_GPU` 被导出为 `CUDA_VISIBLE_DEVICES`；删除了 `--device`，因为它的值是设备名
    （`CUDA0`）而不是索引，所以草案的 `LLAMACPP_GPU=0 --device 0` 根本行不通。
13. §5 —— 配置中加入了 `STARTLUX_LLAMACPP_BIDIR`（默认 `server`，作用于子进程与泳道，冲突的显式值会被
    拒绝）：`LlamaCppBackend` 自己从 `os.environ` 读它（`llamacpp.py:106`），所以没有它，泳道会悄悄以
    `auto`/`request` 运行，第一次 read-out 就会失败。
14. §5 —— 加入 `LLAMACPP_ATTEMPTS`（2），并把 `LLAMACPP_REQUEST_TIMEOUT_S` 映射到 `LlamaCppBackend.timeout`：
    `request_json` 的重试行为（`http.py:29-49`）是 §8 中 502 故事的一部分，而草案从没说 backend 实例是如何
    参数化的。
15. §5 —— `LLAMACPP_QUANT` 对照 GGUF 文件名校验：一个可能与权重不符的自由文本标签会在状态输出里说谎。
16. §6 —— 明确了 flag 验证状态：`--parallel 1`、`--ctx-checkpoints 0`、`-b/-ub`、图片相关 flag 是承重的，
    并由项目自己的测量验证（`engines.md`/`deployment.md`）；`--no-webui`、`--no-slots`、`-ngl 999` 不出现在
    任何项目文档中（它们都存在于 llama.cpp `master`），是构建时的验证项，规则是先丢 `--no-slots`；
    `--override-kv` 只在 GGUF 缺少 `qwen35.attention.causal = false` 时是文档化的补救手段。
17. §6 —— 就绪定义为 `/health` 200（或提前退出 → 立即失败并附日志尾部）加上一道 `/props` 门禁（vision、
    `n_ctx` == ctx、`media_marker`、`mtmd_prompt_whole_when_non_causal`）：`/health` 对 projector 和非因果
    上下文一无所知，缺少 patch 0003 的子进程否则只会警告（`llamacpp.py:137-141`），却悄悄服务被拆分的图片
    micro-batch。patch 0003 现在是硬性启动要求。
18. §6 —— 目标端口上已存在的监听者会被拒绝，绝不连接、绝不跳过（草案的"跳过忙碌端口"可能把池绑到一个模型或
    上下文都不对的残留 `llama-server` 上）。
19. §7 —— 重写了增长规则：按 PID 测量每个子进程的显存（`nvidia-smi --query-compute-apps`），当
    空闲 − 预留 < 1.2 × 最大（实测开销）时停止，删掉了未定义的 `estimate_from()`，全局空闲差值只作为回落
    保留：草案的"开销 = 上一次实测差值"把无关进程的波动混进了开销，而它第一次迭代的估计又与自己"不对它们
    建模"的性质相矛盾。
20. §7/§8 —— 后续启动失败会记录原因（形似 OOM 的日志尾部 vs 其它），而不是总被标为 `vram`：一个坏 flag 或
    被占用的端口绝不能伪装成卡满。
21. §8 —— 为草案漏掉的事件补了失败表行：端口被占、请求期间子进程退出（在途调用经 `LLAMACPP_ATTEMPTS` 次
    尝试后以 `BackendError` → 502 失败；落在重启之后的 retry 是安全的，因为调用无状态）、重启与在途调用竞争
    （不故障转移、不保持到重启完、由客户端重试）、增长期间 Ctrl-C。
22. §9 —— 配置了 key 时 `/pool/status` 需要 API key：`/health` 已经对未认证调用方隐藏引擎细节
    （`server.py:227-229`），而端口、PID 和显存更敏感，所以"不需要 key"并不一致。
23. §9 —— 从状态 JSON 中删掉了 `planned`（增长是自适应的，没有预先计算的计划）；用 `size` + 记录的
    `growth_stopped` 原因替代。
24. §10 —— 接缝修正：S1 拆成 `read_env_file` + `load_config`；S2 的签名加入 `start_one`（草案的
    `plan(config, free_mb)` 无法表达失败的启动，所以"第一个失败致命"不可测）；S3 增加 `transport_factory`
    构造参数（对应 `LlamaCppBackend.transport`，`llamacpp.py:104-115` —— 没有它，轮转测试需要真实 HTTP
    服务端）；S5 改为钉住状态转移而不是自己的 JSON 形状（同义反复风险）；新增 S6 覆盖服务端
    504/inflight/日志行为，否则真实 bug 会从这里溜过去。
25. §10 —— 切片更新（`/props` 门禁与 S6 有了各自的循环），依赖说明也修正了：只有 S3 与 S6 需要 aiohttp；
    S4 的 runner 用 `urllib` 探测，与 `launch.py` 一样，所以草案的"S4 需要 aiohttp"是错的。
26. §11 —— 验收运行修正并扩展：serve 命令需要 `--model`（`cli.py` 要求它；草案的第 3 步不可运行）；服务前
    检查 GGUF 的 `qwen35.attention.causal = false`；图片问题验证不出现拆分 micro-batch 警告；加入一次取消
    释放 slot 的探测；按 PID 记录每子进程显存。
27. §12 —— 风险更新：`-ub` 风险改写为 `LLAMACPP_BATCH`；patch 0003 作为硬性要求，取消释放 slot 的行为作为
    运维方应确认的项目加入。
28. 状态行 —— 标记为已审计并附日期；本节的审计改动可追溯。

## 14. 修订 2 —— 运维方的更正（2026-11-20）

第一次审计在部署形态上有三点弄错了。它们已在上文更正，而不是作为备选追加：

1. **父子关系、单一入口（§1、§2 #13–#15、§4）。** 业务进程才是运维方启动的东西；它是每个推理子进程的父进程，
   也是 `.env` 的唯一读取者。子进程收到 argv 与环境变量，从不收到配置文件。没有单独的 launcher 命令，也没有
   第二个终端。
2. **`.env` 属于业务进程（§5）。** 它承载 `BACKEND`、`MODEL_DIR`、`SERVE_HOST`、`SERVE_PORT` 以及
   `LLAMACPP_*` 启动参数。`--model`、`--backend`、`--host` 和 `--port` 不再是硬性要求；优先级是命令行 >
   `.env` > 内置默认，所以不带参数的 `python -m startlux_decide serve` 就是一次完整部署。
3. **子进程死亡时泳道迁移（§3、§8、§9、§10）。** 更早的草案让请求以 502 失败、由客户端重试。现在池自己绕过
   失败：调用在另一个存活子进程上重试，问题保持钉在新子进程上，死掉的子进程立刻离开存活集合。这之所以成立，
   是因为 Instant 目录从不生成 —— 每次调用都是无状态、确定性的 read-out —— 而 `BackendRequestError`（422）
   仍然绝不重试，因为换个子进程也会同样拒绝。
4. **`lane_moves` 与 `live`/`restarting`/`failed` 状态（§9）** 让"业务进程发现了并绕开了它"变得可观测，而不是
   一行没人看的日志。
5. **测试与验收随之更新（§10、§11）**：迁移的泳道、不迁移的 422、无参数启动，以及请求在途时 `kill -9` 仍
   成功。
6. **日志轮转仍不在范围内**（与修订 1 相同）：研究阶段，日志会被写出，直到部署长期化之前都不删除。

## 15. Gate 2 修订

第二次审计，在运维方的修订 2 之后。每条行级论断都对照当前代码重新验证；修订 2 中有两条陈述互相矛盾，已修正，
其余则细化了未充分规定的机制。

1. §3 —— 迁移规则是有界的：一次调用在失败的那个之后按轮转顺序尝试每个存活、非 suspect 子进程，**每个至多
   一次**；超时的子进程在下一次跳跃前被标为 suspect，`LLAMACPP_SERVE_TIMEOUT_S` 约束整趟遍历。修订 2 的
   "在另一个存活子进程上重试"没有界 —— 在系统性失败上，无界重试链甚至可能等过外层 504。
2. §3 —— 超时不是死亡证明，池也无从分类：`request_json`（`http.py:29-49`）把连接错误、超时和 5xx 合并成一个
   `BackendError`，所以对其中任何一种的响应都相同 —— 排除该子进程（suspect），让 runner 的 `poll()` 判定死
   还是活。修订 2 的"died"措辞暗示了一种代码无法做出的分类。
3. §3 —— suspect 子进程的重新准入是一次**极小 read-out** 的后台探针，而不是 `/health`，间隔是固定的模块
   常量；没有它，一个卡死或只是变慢的子进程会被永久排除，有了它，单次卡死也无法毒化轮转。加入验证项（§11
   第 7 步）。
4. §3 —— `lane()` 在挑选时检查句柄的 `alive()`（`poll()`）；否则 runner 约 1 s 的监督 tick（现已规定，§8）
   会留下一段窗口，把问题交给刚退出的子进程。
5. §3 —— 并发被写明：指针移动是单个事件循环里的一次属性写入；并发的淘汰分组读（`pipeline.py:324`）各自独立
   重试，可能为一个问题累计多次 `lane_moves`，并在新子进程唯一的 slot 上串行。修订 2 说"问题"迁移；单位是
   调用。
6. §3 —— Instant 安全性论断现在引用两道守卫：`cli.py:196`（启动时）与 `pipeline.py:245-246`（每请求）。修订 2
   只引了 CLI 检查，但请求可以设置控制项。
7. §4 —— 四个选项变为默认未设置，具体规定为 `default=None` + `cmd_serve` 顶部、`load_model_folder`
   （`cli.py:195`）之前的解析辅助函数；不用 `argparse.SUPPRESS`。修订 2 说选项"未设置"，却没说解析发生在
   哪里、`None` 意味着什么。
8. §4 —— 来自 `.env` 的 `BACKEND` 值会对照 argparse 的 choices 元组校验：否则 `cmd_serve` 的派发 `else`
   （`cli.py:233-234`）会为一个拼错的 `.env` 悄悄构建 MLX backend。
9. §4 —— `launch-vllm` 保持 `--model` `required=True`（`cli.py:119`），且不获得 `--config`：它留在池的范围
   之外，第二个 `.env` 读取者会与决定 #15 矛盾。
10. §4 —— 说明了每次 `serve` 运行都读 `.env` 的后果（一个多余的 `.env` 也会把 `SERVE_HOST`/`SERVE_PORT`/
    `BACKEND` 喂给非池运行），而不是留给它去制造意外。
11. §4/§5 —— 职责拆分：CLI 辅助函数只解析 `BACKEND`/`MODEL_DIR`/`SERVE_HOST`/`SERVE_PORT`；池的
    `load_config`（要求 `LLAMACPP_*` 键）只在池分支中运行。否则一次带无关 `.env` 的 vllm 运行会因缺少
    `LLAMACPP_BIN` 而失败。
12. §4 —— 格式错误的 `.env` → `ConfigError` → `SystemExit`，绝不忽略；显式指定的缺失 `--config` 报错，默认
    `.env` 缺失则没问题。修订 2 要求了前者，但没说它如何浮现。
13. §8 —— 重写了超时行：超时的调用会迁移（只有当存活集合耗尽时才以 502 失败）。修订 2 的表格仍写"请求以
    502 失败"，与它自己可迁移的泳道矛盾。
14. §8 —— 为卡死子进程、以及重启子进程只有在通过 §6 就绪门禁后才重新进入存活集合，补了行；规定了 runner 的
    崩溃检测机制（一个约 1 s 的 `poll()` 监督任务）。
15. §9 —— `lane_moves` 统计被迁移的**调用**，不是问题（一个淘汰分组可能为同一问题迁移多次调用）；与 §3 的
    并发规则一致。
16. §10 —— S3 的接缝增加了带 `alive()` 的每子进程句柄与作为钉住行为的有界链；新增 S4 卡死用例（接受连接但
    永不应答的假进程）；加入切片 8（链条耗尽、每子进程一次尝试）与 9（挑选时 `alive()`），切片 17 钉住显式
    `--port` 胜过 `SERVE_PORT`。这些正是没有接缝时真实 bug 会溜过去的行为 —— 迁移界、卡死、优先级。
17. §11 —— 加入 `kill -STOP`/`kill -CONT` 卡死步骤（在真实子进程上排除 + 探针重新准入）；探针在真实构建上的
    行为记录为验证项。
18. §12 —— 加入残留项：卡死子进程在被使用前不可见（最多一个请求超时），以及迁移后的并发分组读会在一个 slot
    上串行。后果在研究阶段接受，并写下来。
19. 状态行 —— 记录第二次审计；§1–§14 决定中的任何内容都没有被重新打开（组合保持已决定；父子形态与 `.env`
    归属不变）。

## 16. Gate 2 决定（运维方，2026-11-20）

Gate 2 留下的三个未决点，全部回答"A"/同意并已在上文应用：

1. **统一的 `.env` 优先级（§4、§5）。** 对每次 `serve` 运行和每个键只有一条规则：显式命令行值 > `.env` >
   内置默认。没有按 backend 的例外，`load_config` 内部的 `LLAMACPP_*` 键也遵循同样顺序（真实环境变量优先于
   文件，默认最后）。文档化的后果成立：一个多余的 `.env` 也会把 `SERVE_HOST`/`SERVE_PORT`/`BACKEND` 喂给
   一次 vllm 运行。没有别的东西读 `.env`。
2. **suspect 重新准入用探针 read-out，不用 `/health`（§3）。** suspect 子进程立刻被排除出 `lane()` 的挑选，
   只有一次极小 read-out 通过才回归；只要它保持 suspect，探针就按间隔重复，所以一次坏探针不会永久排除它。
   `/health` 被明确拒绝作为检测器，因为一个卡死的 `--parallel 1` slot 仍会把它回成 200。
3. **探针间隔是配置（`LLAMACPP_PROBE_INTERVAL_S`，默认 15，§5）。** Gate 2 中它是模块常量；现在是 `.env` 键，
   所以排除窗口无需重建即可调，`0` 禁用探针，且该值像其它数值键一样做范围校验。

## 17. 实现记录（2026-11-20）

落地内容，对照 §10 的接缝：

| 接缝 | 模块 | 由什么钉住 |
|---|---|---|
| S1 config | `llamacpp_pool/config.py`（`read_env_file`、`merge_env`、`load_config`） | `tests/test_llamacpp_pool.py` 切片 1（+ `.env` 语法） |
| S2 plan | `llamacpp_pool/plan.py`（`grow`、`StartFailed`、`GrowthResult`、`child_argv`） | 切片 2–4 |
| S3 backend | `llamacpp_pool/backend.py`（`LlamaCppPool`、`PoolLane`） | 切片 5–9（注入的 transport） |
| S4 runner | `llamacpp_pool/runner.py`（`Runner`、`Child`、`http_json`） | 切片 10–14（真实的小型 HTTP 服务端） |
| S5 status | `llamacpp_pool/status.py` | 切片 15 |
| S6 server | `server.py`（`create_app(pool_status=…, decide_timeout=…)`、`GET /pool/status`、504 + `Retry-After`） | `tests/test_pool_server.py` |
| 触点 | `cli.py`（`--config`、`None` 默认值、`_resolve_serve`、池分支）与 `startlux_decide/__main__.py` | `tests/test_pool_cli.py` |

属于决定、而非细节的说明：

* **`__main__.py` 是新增的。** §4 与 §11 把部署写成 `python -m startlux_decide serve`，而这种形式原本不存在：
  包只有 `startlux-decide` 控制台脚本。该模块是两行委托给 `cli.main`，所以两个入口不会分叉；测试两种形式都跑。
* **`_Lane.suspect` 是 runner `Child.suspect` 的视图**，不是第二个 flag：因此 runner 中重新准入子进程的那次
  探针，会在同一次写入里重新准入泳道，这正是 §3 的"回到存活集合"所需要的。
* **切片 13 钉住的是 §3 的结果，而不是 502。** 旁边还有存活子进程的卡死子进程不会让调用失败 —— 调用超时一次、
  迁移、成功；只有当每个存活子进程都失败时才可能到 `BackendError`。
* **`Runner` 多接一个接缝 `tick_s`**（默认 1 s，生产值），所以监督测试大约一秒就跑完。它不是 `.env` 键：它是
  runner 自己的时钟，不是部署旋钮。
* **第一个子进程的失败在 `LlamaCppPool.start()` 中变成 `SystemExit`**，而不是在 runner 里：runner 保持抛
  `StartFailed`（S4 测试与计划的"后续失败停止增长"都需要这个带类型的异常），而池 —— `cmd_serve` 拥有的对象
  —— 把它转换，使 `main()` 打印一行并退出 1，正如 §8 要求。没有构建 `llama-server` 的冒烟运行在下文验证
  清单中。

这里实际执行的验证：`python3 -m unittest -q` → `Ran 378 tests … OK (skipped=118)`，含 17 个池测试、10 个
CLI 测试、5 个服务端钩子测试与 4 个端到端测试（`tests/test_pool_e2e.py`：真实的 `Runner`、`LlamaCppPool`、
`LlamaCppBackend` 与 `create_app` 面对两个假 `llama-server` 子进程 —— 就绪门禁、`/v1/systemone`、
`/pool/status`、被杀子进程使调用迁移、缺失二进制给出干净的 `SystemExit`）；`.env.example` 能通过
`read_env_file` 解析并通过 `load_config` 校验；`python -m startlux_decide --help` 列出 `llamacpp-pool`；以及
在本机（没有已构建的 `llama-server`）运行 `python -m startlux_decide serve --config .env.example` 会以
`the pool could not start: process 0 failed to start …` 退出 1，没有 traceback，也没有留下子进程。

**§11 还需要什么，以及为何没有在这里运行。** 验收运行需要打过补丁的 CUDA 构建与两个 GGUF。在本机
`github.com` 不可达（`gnutls_handshake()` 失败，所以无法克隆 b11549），`cmake` 未安装，且
`/mnt/largefiles/startlux/` 尚不存在 —— 尽管 `www.modelscope.cn` 能应答且 T10 在位。步骤仍完全如 §11 所写：
构建、下载、无参数启动、文本与图片一致性、`kill -9`、`kill -STOP`/`kill -CONT`、取消释放 slot、`Q4_K_M`
数量，以及在本页末尾记录实测数字。

## 18. 验收运行（本机，2026-11-21）

在目标机器上端到端运行；下面每个数字都是实测，不是估计。

**构建。** llama.cpp `b11549`（commit `aa94f2086147cd4bfbcff818ce998dffce5fcb39`），应用补丁 0001-0003
（`git apply --check` 干净；0003 有 4 行和 58 行偏移），`cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
-DLLAMA_CURL=OFF -DGGML_NATIVE=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`。
有两处修正需要保留：否则 CMake 会挑十种 CUDA 架构（50…121a），在 SM 7.5 卡上构建会白白长 ~4×；而
`LLAMA_USE_PREBUILT_UI=ON`（默认）会在构建时试图从 Hugging Face bucket 拉取 web UI，离线时在
`scripts/ui-assets.cmake` 里以 `FATAL_ERROR` 失败 —— `--no-webui` 意味着池从不想要那些资源。`-j15` 下构建
耗时 11 min 45 s，CUDA 12.9.86。二进制是 17,864 字节，因为这个 tag 链接共享库（`libggml-cuda.so.0.26.0` 为
64 MB），所以 `build/bin/` 才是要复制的单位。

构建的 `--version` 是 `0.6.0-dev (build 1, commit aa94f20)`，其 `--help` 接受 §6 的每个 flag。

**文件**（ModelScope `StartLuxAI/StartLux-Decision-v1.1-0.8B-Instant-GGUF`，位于
`/mnt/largefiles/startlux/models/`）：

| 文件 | 字节 | sha256 |
|---|---|---|
| Q8_0 | 811,843,168 | `40060f7f7abbe7a3a537921d892da4503f93b1d548e73eb83e5b67ce5ed91444` |
| Q4_K_M | 529,296,992 | `9a5d52f0d69e86994188aa5a58597e3d09ed602fef5c8a2d34a870b617541e94` |
| mmproj F16 | 204,986,560 | `eac9f79960ffef4ad88bfbb947eb1d1d008681e0b7fc6f2b39e831aeb8992ed0` |

两个 GGUF 都报告 `qwen35.attention.causal = False`（`gguf_dump`），所以不需要 `--override-kv`。

**池大小，实测**（Tesla T10，15,360 MiB，`LLAMACPP_VRAM_RESERVE_MB=1024`，每次运行都因 `vram` 停止增长）：

| 量化 | ctx | 已启动 | 每子进程（按 PID） | 之后空闲 |
|---|---|---|---|---|
| Q8_0 | 16,384 | **4** | 2,944 MiB | 3,127 MiB |
| Q4_K_M | 16,384 | **4** | 2,676 MiB | 4,199 MiB |
| Q8_0 | 8,192 | **6** | 1,952 MiB | 3,193 MiB |
| Q4_K_M | 8,192 | **8** | 1,684 MiB | 1,433 MiB |

§7 的估计（9–10 / 12–13）不成立：16K 下每子进程开销主要由 `-b/-ub == ctx` 的计算缓冲决定，而不是权重，所以
Q8_0 与 Q4_K_M 都只放得下四个。§12 的权衡是真实且经过测量的：8K 上下文换 6 个（Q8_0）或 8 个（Q4_K_M）
子进程。Q8_0 到 Q4_K_M 在 16K 下每子进程只省 ~270 MiB。Q8_0/16K 稳态占用：15,360 − 3,127 = 12,233 MiB，
其余是四个子进程的权重、KV 与计算缓冲；预留（1,024 MiB）是让驱动和任何其它任务还能分配的部分。

**与单进程引擎的一致性**（同一 prompt、同一构建、手动 `llama-server` 上的 `--backend llamacpp`）：

| 请求 | 池（4 子进程，Q8_0/16K） | 单进程 |
|---|---|---|
| 文本，3 个带类型问题 | billing 0.91 / P(yes) 0.73 / level 1.52 | 相同 |
| 图片（`<image>` prompt，mmproj） | P(damaged) = 0.13 | 相同 |

池的 `/health` 报告 `image_prompt: whole (one micro-batch)`，且不出现 "separate micro-batches" 警告，即
patch 0003 在真实图片调用上起了作用。Q4_K_M 的答案略有偏移（0.92 / 0.74 / 1.60），量化本该如此。

**延迟与吞吐**（Q8_0，16K，除非另有说明，每个请求一个问题）：

| 场景 | 1 个子进程 | 4 个子进程 |
|---|---|---|
| 3 个带类型问题（示例客户端） | 0.197 s | 0.207 s |
| 8 并发，短 prompt | 0.204 s | 0.213 s |
| 8 并发，~1.8k token 的 prompt | 1.270 s | 1.244 s |
| 16 并发，~1.8k token 的 prompt | — | 2.358 s（其中单个这样的请求：0.15 s） |

这里的吞吐**不**随子进程数扩展：负载受 prefill 限制，GPU 是瓶颈，所以四个子进程在卡上串行的程度与一个差不多。
池买到的是并发隔离与故障路由（见下），而不是更多 tokens/s。§1 的"吞吐来自进程数"只在 GPU 饱和之前成立，而
对这个 0.8B 模型在 16K 下它已经饱和了。

**注入的故障**（Q8_0，16K，4 个子进程）：

* 20 个并发请求进行到一半时 `kill -9`：**20/20 返回 200**；`lane_moves` 达到 2；被杀子进程立刻离开 `live`
  （`suspect: true`），约 4 s 后以 `restarts: 1` 和新 PID 回归（`process on port 18081 exited; restarting
  it` → `is live again (restart 1)`）。
* `kill -STOP`（卡死：在监听，不应答）且请求在途：该请求耗时 **180.05 s** —— 恰好一个
  `LLAMACPP_REQUEST_TIMEOUT_S` —— 然后迁移并返回 200；`/pool/status` 显示 `live: 3`，该端口
  `state: live, suspect: true`；`kill -CONT` 约 4 s 后（第一次探针 read-out）把它带回 `live: 4`。
* 对业务进程 Ctrl-C：每个子进程都消失，`nvidia-smi` 回到 14,912 MiB 空闲。
* 在一个长请求上 50 ms 后客户端中止：下一个短请求 0.07 s 内应答，所以没有东西卡在该子进程唯一的 slot 上。
  （Instant 从不生成思考，所以这一步原本针对的多分钟取消在这里不会发生；测量只证明 slot 是空闲的。）

**这次运行改变了设计文本的哪些地方**：§7 的进程数估计被上表取代；§12 的 `-b/-ub` 风险已解决（8K 换来
50–100% 更多子进程）；§9 中 `/pool/status` 的 `live`/`suspect` 拆分之所以存在，是因为这次运行显示卡死子进程
否则仍会被算作存活；runner 现在向子进程日志追加而不是截断，因为截断恰好删掉了 §6 要读的崩溃证据。

**最终代码冒烟。** 在上述日志改动之后，用 `LLAMACPP_MAX_PROCS=1` 和默认 `.env` 把整个东西又启动了一次：
`/pool/status` 报告 `size 1, live 1, quant Q8_0, ctx 16384`，示例客户端返回同样的三个答案，子进程日志以新的
头部与 `pid=` 行开始，而上一轮运行的 23 行仍在，Ctrl-C 后 `nvidia-smi` 停在 14,912 MiB 空闲。该 commit 状态
下的完整测试套件：`Ran 380 tests … OK (skipped=118)`。

## 19. 修订 3 —— 两个时钟（2026-12-12）

第一版每次调用只有一个 3 s 的 HTTP 超时，从调用离开池子那一刻起算。在本机用 11K token 的 state 加一张
256x256 图片（运维方的典型请求）实测：一次调用单独就要 **2.9 s**（约 1177 tok/s），而一个三个问题的请求
**6.1 s 后回 502**、把四个子进程全判成 suspect —— 因为每个调用排队的时间都记在了它自己的预算上。缺陷在时钟的
归属，不在池子的大小。

改动（§3、§5、§8）：

* `LLAMACPP_REQUEST_TIMEOUT_S` 变成每次调用的**计算**预算（默认 10 s），也是唯一判子进程死的东西；
  `LLAMACPP_SERVE_TIMEOUT_S`（默认 60 s）只回 504，绝不标记子进程。
* 一个子进程同一时刻只算一个（每泳道一把锁，与 `--parallel 1` 对齐），计算时钟量的才是计算；每个在算的子进程
  占一个 GPU 许可（`LLAMACPP_MAX_COMPUTE`，默认 2），固定预算才诚实 —— 四个子进程同时算只是在一张 GPU 上
  时间片轮转，总吞吐不变、每个更慢。
* 被取消的调用（504，或客户端放弃）让该泳道冷却一个预算，并把这期间的 GPU 许可扣住；它永远不是 suspect（已由 §20 取代：现在取消会立即释放锁与许可）。
* 池以 `attempts=1` 构建子进程：固定预算内的传输层重试只会凭空制造 suspect。

本机验收（4 个子进程、Q4_K_M、16K 上下文、`max_compute=2`；11K token state 加一张图，开启 `return_details`）：

| 请求 | 墙钟 | 服务端 `timing_ms.wall` | 结果 |
|---|---|---|---|
| 1 个问题 | 2.82 s | 2813 ms | 200 |
| 3 个问题 | 8.35 s | 8352 ms | 200（旧的 3 s 预算下是 6.1 s 回 502） |
| 7 个问题 | 18.88 s | 18874 ms | 200 |
| 2 个 7 问 + 1 个 1 问，同时打 | 整块 40.6 s | 每个请求 21.9–38.0 s | 全部 200 |

前后 `lane_moves` 都是 0，`/pool/status` 都是 `live 4/4`、无 suspect —— 包括那个曾经把池子打崩的并发块。数字和
算术一致：这张卡上一个问题约 2.7 s GPU，所以 7 个问题约 19 s、15 个排队问题约 40 s。池子不能让一张 GPU 变快，
它只让等待有上界、判决更诚实。两个 7 问请求后面的一个 1 问请求要等轮到自己（上表并发块里 40.6 s）：这是
GPU 饱和时的先进先出，不是配置错误。改动后的完整测试：`Ran 394 tests … OK (skipped=118)`。两个门禁修复都有
"回退即失败"的测试钉住：兜底值一条，以及一个时序覆盖 gh-90155 真实丢失窗口的取消测试（在 Python 3.9.23 上把
`_take` 换成裸 `acquire` 会让信号量卡死，该测试 1 秒内失败）。

## 20. 修订 4 —— 客户端断开就停止工作（2026-12-15）

客户端超时并关闭连接后，过去 handler 与上游生成仍会继续：`serve` 没有以 aiohttp 的 `handler_cancellation=True`
运行，池还假设被取消的调用会让子进程继续算（§19 的 `cooling_until` / 延迟许可逻辑）。这浪费 GPU 工作，并让
`--parallel 1` 的子进程继续占着没人会读的请求。

改动（§3、§4、§8）：

* `serve` 以 `web.run_app(..., handler_cancellation=True)` 运行（`cli.py`），客户端断开就会取消请求 handler，
  取消沿 `wait_for`、`_gather`、泳道调用和到 llama-server 的 aiohttp 请求传播。TCP 连接关闭；llama-server
  看到 `req.is_connection_closed`，停止等待其响应 reader 并发出 `SERVER_TASK_TYPE_CANCEL`。
* `server.py` 的 envelope 将取消的请求记为访问日志 status 499（字段与其它行相同）；对决策 POST 再记请求日志
  status 499、`"response": null`、`"cancelled": true`，然后重新抛出。普通请求日志行不变（没有 `cancelled`
  字段）。
* 池删除 `cooling_until`、泳道偏好、残余预算扩展和延迟许可释放：被取消的调用立即归还泳道锁与 GPU 许可，永不
  标 suspect（不增加 `lane_moves`）。传输后备超时为一个计算预算加 `TRANSPORT_GRACE`。
* 接受的失败模式是上游取消延迟：如果某个 llama-server 构建在下一个调用开始后仍继续算，排在残余后的调用可能
  耗尽自己的计算预算并被标 suspect。验收项是 §11 第 8 步：请求中途断开，再向同一子进程发短请求应很快应答。

测试：`tests/test_pool_cli.py` 钉住 `handler_cancellation=True` 参数；`tests/test_pool_server.py` 对
`AppRunner(handler_cancellation=True)` 关闭真实 TCP 连接，检查取消、499 日志与 inflight 归零；
`tests/test_llamacpp_pool.py` 钉住锁等待点、GPU 许可等待点和计算中取消，无冷却、无许可泄漏。
