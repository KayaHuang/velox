=============================
Velox 在 ARM 上的 NEON / SVE 向量化
=============================

本页面面向 Velox 开发者，聚焦 **ARM（AArch64）平台**上的 SIMD（Single Instruction Multiple Data）
优化：Velox 如何利用 **NEON**（以及代码中已有但默认未启用的 **SVE** 路径）来加速执行引擎算子和关键基础组件。

.. note::

   - Velox 的 SIMD 代码以 **可移植** 为目标：绝大多数地方使用 `xsimd <https://github.com/xtensor-stack/xsimd>`_
     进行零开销抽象，让同一套实现同时覆盖 x86（SSE/AVX）和 ARM（NEON）。
   - 在当前仓库的文档中（见 :doc:`/develop/simd`），**NEON 标记为 “Used in Velox: Yes”**；
     **SVE 标记为 “No”**。源码里存在 ``XSIMD_WITH_SVE`` 的分支实现，更多是为可扩展性与试验性支持保留，
     默认构建/CI 通常不会开启 SVE。

总体思路：以“批处理 + 位掩码”为中心
------------------------------

Velox 的核心执行模型是“按列批处理（vectorized）”。在 SIMD 相关热点路径里，常见模式是：

1. **批量加载**一段连续/半连续的数据进入 SIMD 寄存器（``xsimd::batch<T>``）。
2. **批量比较 / 计算**得到 ``batch_bool``。
3. 将 ``batch_bool`` **压缩为位掩码**（bit mask），用于：
   - 快速判断“全过 / 全不过”
   - 快速定位命中的 lane（``ctz``、``popcount``）
   - 将命中元素**压缩到前缀**（SIMD 版 ``partition``）
4. 使用 **gather / maskGather** 从非连续地址批量取数（在 x86 AVX2 有真 gather 指令；ARM 侧通常走通用实现）。

这些基础能力集中在：

- ``velox/common/base/SimdUtil.h``
- ``velox/common/base/SimdUtil-inl.h``

里面包含：

- ``toBitMask`` / ``fromBitMask``（向量 mask 与 bit mask 转换）
- ``leadingMask``（前 n 个 lane 有效）
- ``filter``（按 bit mask 压缩元素/索引）
- ``gather`` / ``maskGather``（非连续加载）
- ``HalfBatch`` / ``Batch64`` / ``Batch128``（解决“索引向量宽度与数据向量宽度不匹配”等问题）
- ``simdStrstr``、``memcpy``、``memset`` 等常用微内核

NEON：Velox 如何“真正落到指令级”
------------------------------

很多 SIMD 运算通过 ``xsimd`` 表达（例如 ``==``、``&``、``select``、``load_unaligned``），由编译器在 ARM 上生成 NEON 指令。
但 Velox 也有少量 **显式 NEON intrinsic / 汇编** 来补齐 ``xsimd`` 尚未覆盖或性能更敏感的点：

1) ``batch_bool -> bit mask``（``toBitMask``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在 ``velox/common/base/SimdUtil-inl.h`` 中，对 ``XSIMD_WITH_NEON`` 的实现使用了 NEON 指令把每个 lane 的最高位提取并折叠成一个整数：

- ``vld1q_s8``：加载移位表
- ``vandq_u8`` / ``vdupq_n_u8``：保留高位并构造掩码
- ``vshlq_u8``：按 lane 做变长移位，把高位“搬到”目标 bit 位置
- ``vaddv_u8`` + ``vget_low_u8``/``vget_high_u8``：水平求和合并成 16-bit mask

这样做的意义是：后续逻辑用普通整数的位运算（``popcount``、``ctz``）就能快速处理分支与压缩。

2) 32-bit -> 16-bit 打包（``pack32``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``pack32`` 在 NEON 下使用 ``vmovn_s32``（narrow）把两个 ``int32`` 向量压缩为一个 ``int16`` 向量，并用 ``vcombine_s16`` 拼接。
典型用途是把两批 32-bit 结果压缩/重排为更紧凑的布局，减少后续带宽。

3) HalfBatch / 向量半切与扩展（``getHalf``）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在 “索引是 32-bit、数据是 64-bit” 的 gather 场景里，往往需要把 ``int32`` 向量的一半 lane 取出并扩展为 ``int64``：

- ``vget_low_s32`` / ``vget_high_s32``：取前/后半
- ``vmovl_s32`` / ``vmovl_u32``：扩展到 64-bit lane

4) CRC32（ARMv8 CRC 扩展）
~~~~~~~~~~~~~~~~~~~~~~~~

``velox/common/base/SimdUtil-inl.h`` 在 NEON/SVE 分支里使用了 ``crc32cx`` 指令（内联汇编）
实现 ``crc32U64``。这类指令不属于 NEON 向量指令本身，但属于 ARM 常见的硬件加速指令集扩展，
在哈希、校验等路径里可减少纯软件实现成本。

5) HashTable tag 向量加载（NEON 128-bit）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Velox 哈希表（``velox/exec/HashTable.h``）的关键设计是：**一个 bucket 的 16 个 tag 连续存放**，正好是 **16 字节**。
在 ARM 上，这 16B 会用 NEON 一次性加载到 ``xsimd::batch<uint8_t, xsimd::neon>``（见 ``loadTags`` 的 ``vld1q_u8`` 分支）。

这为后续的“批量 tag 比较 -> 位掩码 -> 只对命中的 slot 做 key 比较”提供了基础。

加速了哪些算子/路径（面向 ARM NEON）
--------------------------------

下面列举的是 **Velox 执行引擎与核心组件**中，SIMD（因此在 ARM 上对应 NEON）最典型、最直接影响算子性能的路径。

1) HashJoin / HashAggregation：HashTable 的向量化探测
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

相关文件：``velox/exec/HashTable.h``、以及 :doc:`/develop/hash-table`

关键点：

- **Bucket 结构为 128B（两条 cache line）**，其中：
  - 16B tags（每个 slot 1B tag，实用 7 bits）
  - 16 * 6B 指针（48-bit 指针压缩）
  - 16B padding（对齐与布局留白）
- 探测（probe）时先做 **SIMD tag compare** 快速筛选候选 slot，
  再对候选进行 key 解引用比较（避免对 bucket 内所有 slot 做昂贵的 key 比较）。

这类向量化设计对算子级的收益体现在：

- HashJoin：probe 侧批量 key 查找时减少分支与随机访问
- HashAggregation：group-by key 的查找/插入（以及重哈希过程中）提高吞吐

2) DWIO 扫描与下推过滤：批量 ``testValues`` + bitmask 压缩
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

相关文件：``velox/dwio/common/DecoderUtil.h``（``processFixedFilter`` 等）

典型流程是：

- 读取一批定长值到 ``xsimd::batch<T>``
- 调用 ``filter.testValues(values)`` 得到 ``batch_bool``
- ``simd::toBitMask(...)`` 得到 bit mask
- 根据 bit mask：
  - 快速走 “全过/全不过” 分支
  - 或者用 ``simd::filter`` 把通过的 **row index** 与 **value** 压缩写入输出缓冲

收益点：

- 过滤（Filter pushdown）是 scan-heavy 的热点：减少逐行分支与标量循环开销
- “位掩码 + 压缩写入”让输出更紧凑，降低后续算子处理负担

3) 字符串搜索微内核：``simdStrstr``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

相关文件：``velox/common/base/SimdUtil-inl.h``（实现）、``velox/common/base/benchmarks/StringSearchBenchmark.cpp``（基准）

做法是用 ``CharVector``（在 ARM 上是 NEON 的 ``batch<uint8_t, neon>``）批量比较 “needle 的首字符/末字符”，
仅对命中的位置再做 ``memcmp``，减少大量 “首字符不匹配” 的无效比较开销。

4) 通用内存操作：``simd::memcpy`` / ``simd::memset`` / bitmap 工具
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

这些函数常被 scan、解码、向量重排等路径调用。它们通常以 SIMD 最大寄存器宽度为单位读写，并在常量长度时更易被编译器展开。

SVE：现状、难点与源码中的“预留实现”
--------------------------------

虽然当前文档里 SVE 标注为默认未用，但源码里可以看到 ``XSIMD_WITH_SVE`` 的多个分支，反映了 Velox 对 SVE 的适配思路：

- **SVE 是可伸缩向量长度**：lane 数量运行时可变（在源码中可见 ``svcntb()`` 用来获取向量字节数/推导 lane count）。
  这会让很多“固定宽度 SIMD”的技巧（预计算置换表、固定 lane 的 mask/permute）变得更复杂。
- **功能覆盖不齐**：例如 gather 在 ARM/SVE 侧往往落回通用实现（循环加载），而不是像 AVX2 那样有直接的 gather 指令。
- **工具链/类型细节**：源码里还有针对 GCC 的 SVE ``svbool_t`` reinterpreting 问题的 workaround
  （见 ``leadingMask<float/double>`` 的条件编译注释）。

如果你希望在 ARM 上进一步引入/验证 SVE：

- 优先从 ``velox/common/base/SimdUtil-inl.h`` 的 SVE 分支补齐热点原语（例如更高效的 filter/compress、gather 等）
- 同时扩展 CI/基准来覆盖 SVE 配置（避免只在本地有效）

设计要点总结（为什么数据结构/算法要这样设计）
------------------------------------------

1. **把“比较结果”统一压成 bit mask**，用位运算驱动分支与压缩，这是 Velox SIMD 代码最核心的组织方式之一。
2. **HashTable 的 tag 区域按 16B 连续布局**，让一次 NEON load 就能覆盖一个 bucket 的全部 tag，极大减少 probe 的标量比较。
3. **过滤/扫描路径用“压缩写入（compress-store）”替代 scatter**，配合 ``byteSetBits`` 查表置换，降低写放大与缓存污染。
4. **HalfBatch/Batch64** 等小型向量类型用来解决“向量宽度不匹配”的工程问题（特别是索引/数据位宽不同的场景），
   这是把 SIMD 真正落地到复杂执行引擎的关键细节。

