# 双边质量匹配学习台

输入两组加权嵌入，计算双边总质量相同的连续概率耦合。成本为嵌入平方距离乘正尺度，熵正则约定为每条边质量乘其自然对数减质量。学习器根据最优耦合学习一个成本尺度，使用带动量的更新。数据并行进程负责不同完整问题。

需要 Python 3.9+、C++20 和 Make，无第三方运行时依赖。本机验证为 Mac16,10 ARM64、16 GiB。ASan 使用可加载动态运行库的 Python 3.11。

```sh
make check
make bench
make sanitize
python3 masslab.py fixture > demo.ndjson
python3 masslab.py solve demo.ndjson --chunk 1
python3 masslab.py report demo.ndjson
python3 masslab.py train demo.ndjson --workers 2 --save model.json
python3 masslab.py train demo.ndjson --model model.json
```

每行严格 JSON 对象，字段为 id、x、y、a、b、epsilon。x 和 y 为同维有限实数矩阵。a、b 为严格正有限质量向量，总质量相同。epsilon 为正正则强度。行必须以换行结束，UTF-8 字节可任意分块，重复对象键报错。求解输出质量矩阵、正则目标、势、残差和收敛状态。未收敛结果可诊断，不能用于训练。基线限制为完整稠密成本和正质量边际。

## 坐标文本成本

成本不必由嵌入距离导出。坐标文本以稀疏坐标直接声明成本，因此尺寸、边际质量与正则可与成本写在同一输入里，不来自距离的成本也能完整保留。每个问题是一个空白分隔的记号块：

```text
problem <id> n <行数> m <列数> epsilon <十进制> [symmetric] entries <条目数>
a <正十进制> ...
b <正十进制> ...
<行> <列> <十进制贡献> ...
end
```

- `#` 开始注释，直到下一行；记号按任意空白（空格、制表、回车等）切分，UTF-8 字节可任意分块喂入，十进制指数可跨分块边界拼接。
- 同一坐标的多条贡献相加；未出现的位置成本为零（仍是普通可走边，不是禁边）。
- `symmetric` 要求方阵：非对角条目同时写入 `(i,j)` 与转置 `(j,i)`，对角条目只计一次；两半同时声明时，各位置按每条目的实际贡献相加。
- 坐标越界、声明条目数不符、被截断或非法的数值、非有限总和、非方阵的对称声明都会拒绝整个当前问题，并在 `CoordinateReader.errors` 记录字节位置；此前已完整解析的问题仍可使用，解析器从下一个 `problem` 重新同步。流在记号或问题中途结束属于成帧错误，直接抛异常并令该读取器失效。
- 读取保持调用者的源-目标顺序：行对应源边际 `a`，列对应目标边际 `b`，不做转置。

显式成本矩阵在训练中与距离矩阵使用同一尺度规则 `cost = exp(theta) * C`，所以坐标文本、显式矩阵与等价嵌入产生的尺度更新逐位一致（容差 1e-8）；`theta=0` 时矩阵原样使用。

```sh
python3 masslab.py coordinate-fixture > coord.txt        # 固定种子 18 的 24x20 全坐标成本
python3 masslab.py solve coord.txt --chunk 1             # 任意字节分块读取
python3 masslab.py train coord.txt --save model.json
python3 masslab.py report coord.txt                      # 被拒绝块计数并以退出码 2 报告
```

`solve`、`train`、`report` 按首个非空白记号自动识别坐标文本（`problem`）与 JSON 记录，也可用 `--format coordinate|json` 强制指定。

