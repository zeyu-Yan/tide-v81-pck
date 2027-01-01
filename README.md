# TIDE v8.1 · L1-first 与按需学科知识增强

这个仓库只放方法、测试和双臂小样本入口。依赖原 TIDE 实验机上的 tide/v7、tide/tide63、environment、baselines/common、scripts、data。请在原项目旁边新建工作目录，保留旧实验目录和历史运行。克隆路径可任意，TIDE_ROOT 指向包含 v7 的 tide 目录。

## 在实验机上运行

在已配置原项目 Python 环境和模型网关的终端执行。Python 3.9 以上，使用原环境依赖。以下是 Bash 示例。

~~~bash
cd tide-v81-pck
export TIDE_ROOT=/path/to/project/tide
export PYTHONUTF8=1
export LIB="$TIDE_ROOT/v8.1/runs/val_v81_4x40/libs/lib_v8_frozen.json"
python -B -m tests.test_v81
python -B -m unittest tests.test_pck -v
python -B small_pair.py --lib "$LIB" --n 5 --out pck_dev5
~~~

最后一条命令才会发起模型调用。默认读取实验机已配置的 LLM_APP_ID、LLM_API_KEY 和原有网关。不要将密钥写入 git。首次运行用空的 --out 名称。默认只用 dev 前五名，Full 与 L1-only 共享冻结库、模型、基础提示与学生序列。--offset 和 --n 可调。请将 runs/pck_dev5/share_summary.json 返回给分析端。无需传学生原始轨迹。

在 Windows PowerShell 中，先设置 $env:TIDE_ROOT 指向原包的 tide 目录，设置 $env:PYTHONUTF8='1'。运行 python -B small_pair.py --lib "冻结库的完整路径" --n 5 --out pck_dev5 即可。

## 汇总已经跑完的双臂实验

~~~bash
python -B small_pair.py --summarize /path/to/paired_run
~~~

此命令只读已有成对的 v7*.json 文件并写出聚合结果，不调用模型。要求两个臂在同一份学生文件中，标识为 TIDE-v8 和 TIDE-v8_l1_only。旧日志如果没有 base_instruction 和 base_input_sha256，只能就已记录字段进行分叉定位。

- macro5_full_minus_l1 按两臂各自五阶段均值求差。任一阶段在任一臂缺失时为 null，不把其余阶段均值当成五阶段结果。原报告在阶段缺失时会跳过缺项。
- student_mean_full_minus_l1 是先按学生聚合的配对均差。student_pair_report 与 macro_pair_report 的区间分别来自原报告 paired 和 macro_5stage.paired。
- active、inactive_after_prior、inactive_never_yet 三项按课互斥，分别为本课触发、本课未触发但此前用过、截至本课未用过。切片只作描述。
- first_divergence_* 统计首次干预前可观察到的首处分叉。学生发言、基础输入、基础动作、其他轨迹差异分开计数。不能据此估计单卡因果收益。
- L2 拒绝、引文校验不通过、输出格式不合规均原样返回 L1。每课同卡最多应用一次。需要调用修正器时，即使最终拒绝也消耗一次模型请求。
- 只在相同卡片版本和相同参照库下累积验证记录。B2 用 A0，后续用 CHAMP，不混合两种证据。零触发 L2 保留为 validating，不进入最终冻结库。所有新变异按正 LO 增量与未完成率容差统一判断，原 --revise-lo-floor 仅为兼容旧指令保留。老的增量文件不能与此版本混跑。
- 建库命令仍为 python -m tide_v81.build_v8 run_all，只有明确需要完整建库时才执行。请用新目录。

## 跨机同步

使用 GitHub 私有仓库时，在实验机拉取代码用 git pull --ff-only。实验结果默认被 Git 忽略，单独返回 share_summary.json。如果先从离线 bundle 克隆，待 GitHub 建好后可用 git remote set-url origin <私有仓库地址> 切换远端。
