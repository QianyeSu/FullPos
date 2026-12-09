/* ==========================================================================
   FullPos Docs — Theme Switcher, Bilingual EN/中文, Code Tabs &
   Interactive Right-Hand Vertical Scroll Ruler
   Apache-2.0
   ========================================================================== */

(function () {
  'use strict';

  var SECTIONS = [
    { id: 'fullpos', en: 'FULLPOS', zh: 'FULLPOS' },
    { id: 'highlights', en: 'HIGHLIGHTS', zh: '核心特性' },
    { id: 'benchmarks', en: 'BENCHMARKS', zh: '性能基准' },
    { id: 'code', en: 'CODE', zh: '代码示例' },
    { id: 'domains', en: 'DOMAINS', zh: '领域架构' },
    { id: 'get-it', en: 'GET IT', zh: '快速安装' }
  ];

  var I18N = {
    en: {
      'nav.fullpos': 'FULLPOS',
      'nav.highlights': 'HIGHLIGHTS',
      'nav.benchmarks': 'BENCHMARKS',
      'nav.code': 'CODE',
      'nav.domains': 'DOMAINS',
      'nav.getit': 'GET IT',
      'nav.atlas': 'ATLAS',
      'eye.fullpos': '01 / FULLPOS',
      'eye.fullposMeta': 'PURE RUST · OPENIFS CY49R1 · V0.4.1',
      'hero.title': 'Atmospheric post-processing, <span class="accent">compiled to Rust.</span>',
      'hero.sub': 'Standalone OpenIFS CY49R1 FULLPOS, ecTrans spectral transforms, and MIR horizontal/conservative remapping in one ~4.6–6.5 MiB Python wheel. Transform T<sub>L</sub> spherical harmonics, terrain-following η model columns, regular Gaussian, and nested HEALPix grids into pressure/isentropic/PV fields at up to 95.7× speedups and −94.8% peak memory—with zero Fortran, C, FIAT, OpenBLAS, or MPI installs.',
      'hero.ctaInstall': 'PIP INSTALL FULLPOS',
      'hero.ctaAtlas': 'ARCHITECTURE ATLAS ↗',
      'hero.ctaGithub': 'VIEW ON GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · 30 BINARY WHEELS · PYTHON 3.10–3.15 · LINUX · MACOS · WINDOWS',
      'eye.highlights': '02 / HIGHLIGHTS',
      'eye.highlightsMeta': 'ZERO FORTRAN · BIT-EXACT PARITY',
      'hl.title': 'Model physics, <span class="accent">zero C glue.</span>',
      'hl.lead': 'Five pure-Rust crates engineered to replace gfortran/ecTrans/FIAT chains with deterministic speed.',
      'hl.c1Title': 'Standalone Binary Wheel',
      'hl.c1Desc': 'Single ~4.6–6.5 MiB extension (fullpos._fullpos_rs) across 30 wheels (Linux x86_64/aarch64, macOS arm64/x86_64, Windows) with zero Fortran, C, OpenBLAS, or MPI runtime dependencies.',
      'hl.c2Title': 'Spectral T<sub>L</sub> &amp; HEALPix SH',
      'hl.c2Desc': 'faer DGEMM Legendre quadrature + realfft transforms up to explicit ntrunc (T639 on F480), Helmholtz decomposition, Cesaro/KE spectra, HEALPix SH, LAM Boyd E-zone, and Schmidt stretched transforms.',
      'hl.c3Title': 'MIR Horizontal &amp; Conservative',
      'hl.c3Desc': 'SUHOW/FPINT/WENO/LSM surface masking, 1st/2nd-order &amp; FCT/CAAS positive-definite conservative remapping, SphereKdTree KNN/Voronoi, FiniteElement, NablaFilter FVM, Arakawa-C, Cubed-Sphere, and .fpw mmap weights.',
      'hl.c4Title': 'APACHE / LESCALE &amp; Calculus',
      'hl.c4Desc': 'Exact OpenIFS CY49R1 moist GPRCP vertical interpolation (P, θ, H, PV), OpenIFS 927 PORO1!=PORO2, PPM conservative vertical remap, SL3D trajectories, CAPE/CIN/SRH/MSLP/tropopause, prefix-free column_cumsum, native 7-grid mass_streamfunction, and vertical_velocity.',
      'hl.c5Title': 'v0.4.1 Open Governance',
      'hl.c5Desc': 'Tune PlannerPolicy headroom (0.70), low-RAM clamping, RSS governor hysteresis, RuntimeConfig LRU/tile caps, ThermodynamicConstants.top_pressure, TropopauseConfig, CapeBounds, and FE Newton tolerances without recompiling wheels.',
      'hl.c6Title': 'O(1) Streaming &amp; gribx I/O',
      'hl.c6Desc': 'Zarr v3 / Icechunk chunk-aligned stream_regrid (~395 MiB flat RSS), cross-chunk StreamingBudgetAccumulator (17 moments), co-sized ProcessPoolExecutor plans, PEP 561 .pyi + .fp xarray accessor, and seamless gribx>=0.5.0 GRIB I/O.',
      'eye.benchmarks': '03 / BENCHMARKS',
      'eye.benchmarksMeta': '1979-01 ERA5 137L · 28 THREADS · VMHWM',
      'bench.title': 'Up to 95.7× faster. <span class="accent">−94.8% RSS.</span>',
      'bench.lead': 'Measured on real 1979-01 ERA5 137-level data (T639 / N320 542,080 cols → F480 / 37P) on a 40-core Linux HPC compute node.',
      'kpi.k1Label': 'HORIZ MONO WARM',
      'kpi.k1Sub': 'N320→F480 137L (27.09s → 0.388s)',
      'kpi.k2Label': 'VERT APACHE F64',
      'kpi.k2Sub': 'u,v,q 0.0 bit-exact vs Fortran',
      'kpi.k3Label': 'PEAK RSS SAVING',
      'kpi.k3Sub': '32.1 GiB → 1.68 GiB native f32',
      'kpi.k4Label': 'GOLDEN ORACLE AUDIT',
      'kpi.k4Sub': '0 unexpected float64 outliers',
      'btab.workload': 'Workload (Real 1979-01 ERA5 137L)',
      'btab.fortran': 'Fortran / Base',
      'btab.rust': 'Pure-Rust FullPos',
      'btab.speedup': 'Speedup / RSS',
      'btab.parity': 'Parity',
      'eye.code': '04 / CODE',
      'eye.codeMeta': 'SPECTRAL · HORIZONTAL · VERTICAL · STREAMING',
      'code.title': 'Clean Python <span class="accent">workflows.</span>',
      'code.lead': 'High-level xarray accessors, zero-copy NumPy kernels, and adaptive Zarr v3 streaming.',
      'tab.spectral': 'Spectral &amp; HEALPix',
      'tab.horizontal': 'Horizontal &amp; LSM',
      'tab.vertical': 'Vertical &amp; Weather',
      'tab.msf': 'MSF &amp; Continuity',
      'tab.streaming': 'Streaming &amp; v0.4.1',
      'tab.gribx': 'gribx I/O',
      'btn.copy': 'COPY',
      'btn.copied': 'COPIED',
      'eye.domains': '05 / DOMAINS &amp; ATLAS',
      'eye.domainsMeta': '5 RUST CRATES · OPENIFS + MIR + OCEAN',
      'dom.title': 'Five crates, <span class="accent">one wheel.</span>',
      'dom.lead': 'Modular pure-Rust architecture spanning OpenIFS CY49R1, ECMWF MIR 1.30.2, HEALPix, and coupled ocean coordinates.',
      'dom.crateHead': 'RUST WORKSPACE &amp; PYTHON LAYER',
      'dom.guideHead': 'DOMAIN GUIDES &amp; REPORTS',
      'dom.atlasEyebrow': 'INTERACTIVE ARCHITECTURE ATLAS',
      'dom.atlasTitle': 'Explore every FullPos kernel vs OpenIFS CY49R1 &amp; MIR 1.30.2',
      'dom.atlasDesc': 'Inspect all implemented algorithms, cross-crate dependencies, and module coverage inside the interactive Architecture Atlas.',
      'dom.atlasBtn': 'OPEN ARCHITECTURE ATLAS ↗',
      'eye.getit': '06 / GET FULLPOS',
      'eye.getitMeta': 'PYPI · 30 WHEELS · APACHE-2.0',
      'get.title': 'Install <span class="accent">in seconds.</span>',
      'get.lead': 'Zero compilers or C libraries required. 30 prebuilt wheels for Linux, macOS, and Windows.',
      'get.pkgHead': 'PYTHON PACKAGE',
      'get.extraDesc': 'Optional extras: <code>pip install &quot;fullpos[io]&quot;</code> (netCDF4 + h5netcdf) and companion pure-Rust GRIB I/O <code>pip install &quot;gribx&gt;=0.5.0&quot;</code>.',
      'get.resHead': 'RESOURCES',
      'get.resDesc': 'Browse the interactive Architecture Atlas, changelog, benchmark audit reports, and release wheels on GitHub &amp; PyPI.',
      'get.atlasBtn': 'ARCHITECTURE ATLAS ↗',
      'get.repoBtn': 'GITHUB REPO ↗',
      'foot.copy': 'FULLPOS · APACHE-2.0 · OPENIFS CY49R1 + MIR',
      'foot.atlas': 'ATLAS',
      'foot.val': 'VALIDATION',
      'foot.issues': 'ISSUES'
    },
    zh: {
      'nav.fullpos': 'FULLPOS',
      'nav.highlights': '核心特性',
      'nav.benchmarks': '性能基准',
      'nav.code': '代码示例',
      'nav.domains': '领域架构',
      'nav.getit': '快速安装',
      'nav.atlas': '架构图谱',
      'eye.fullpos': '01 / FULLPOS',
      'eye.fullposMeta': '纯 RUST 内核 · OPENIFS CY49R1 · V0.4.1',
      'hero.title': '大气模式后处理，<span class="accent">纯 Rust 原生加速</span>。',
      'hero.sub': '将完整的 ECMWF OpenIFS CY49R1 FULLPOS、ecTrans 球谐谱变换与 MIR 水平/守恒重网格封装为单个 ~4.6–6.5 MiB Python 轮子。支持 T<sub>L</sub> 球谐谱空间、地形追随 η 垂直坐标、高斯网格与嵌套 HEALPix，最高提速 95.7× 并降低 94.8% 峰值内存，零 Fortran / C / FIAT / OpenBLAS / MPI 依赖。',
      'hero.ctaInstall': 'PIP INSTALL FULLPOS',
      'hero.ctaAtlas': '交互架构图谱 ↗',
      'hero.ctaGithub': '访问 GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · 30 个预编译轮子 · PYTHON 3.10–3.15 · LINUX · MACOS · WINDOWS',
      'eye.highlights': '02 / 核心特性',
      'eye.highlightsMeta': '零 FORTRAN 依赖 · 比特级精度对齐',
      'hl.title': '模式物理内核，<span class="accent">告别 C 胶水。</span>',
      'hl.lead': '五大纯 Rust Crate 协同替代传统 gfortran / ecTrans / FIAT 工具链，兼顾决定性精度与极低内存。',
      'hl.c1Title': '独立自包含二进制轮子',
      'hl.c1Desc': '全跨平台 30 个预编译轮子（Linux x86_64/aarch64、macOS arm64/x86_64、Windows）内仅含单个 ~4.6–6.5 MiB 扩展模块 fullpos._fullpos_rs，彻底零 Fortran/C/MPI 运行时依赖。',
      'hl.c2Title': '球谐谱 T<sub>L</sub> 与 HEALPix 变换',
      'hl.c2Desc': '基于 faer DGEMM 勒让德正交与 realfft 的全谱变换（支持显式高截断如 F480 上 T639）、Helmholtz 分解、Cesaro/动能谱、HEALPix 谱变换、LAM Boyd E 区及 Schmidt 拉伸变换。',
      'hl.c3Title': 'MIR 水平插值与守恒重网格',
      'hl.c3Desc': '内置 SUHOW/FPINT/WENO/LSM 海陆掩膜插值、一阶/二阶与 FCT/CAAS 正定守恒映射、SphereKdTree KNN/Voronoi、有限元、Nabla 有限体积算子、Arakawa-C、Cubed-Sphere 及 .fpw 内存映射权重缓存。',
      'hl.c4Title': 'APACHE / LESCALE 与垂直微积分',
      'hl.c4Desc': '严格对齐 OpenIFS CY49R1 湿气体 GPRCP 垂直插值（P/θ/H/PV）、927 地形重构 PORO1!=PORO2、PPM 守恒重映射、SL3D 三维轨迹、CAPE/CIN/SRH/MSLP、column_cumsum、7 网格质量流函数与连续方程垂直速度。',
      'hl.c5Title': 'v0.4.1 全链路参数可调与治理',
      'hl.c5Desc': '无需重编二进制即可调节 PlannerPolicy 内存余量（0.70）、低内存主机限幅、RSS 迟滞反馈、RuntimeConfig 缓存容量、ThermodynamicConstants.top_pressure、TropopauseConfig、CapeBounds 与有限元牛顿迭代容差。',
      'hl.c6Title': 'O(1) 流式执行与 gribx 联动',
      'hl.c6Desc': '支持 Zarr v3 / Icechunk 块对齐流式重网格（~395 MiB 恒定峰值内存）、跨块 17 矩垂直流式累加器、协同进程池规划、PEP 561 .pyi + .fp xarray 访问器，并与纯 Rust GRIB 引擎 gribx>=0.5.0 无缝协同。',
      'eye.benchmarks': '03 / 性能基准',
      'eye.benchmarksMeta': '1979-01 ERA5 137 层 · 28 线程 · KERNEL VMHWM',
      'bench.title': '最高提速 95.7×。<span class="accent">内存直降 94.8%。</span>',
      'bench.lead': '基于真实 1979-01 ERA5 137 层模式数据（T639 / N320 542,080 格点 → F480 / 37 等压面）在 40 核 Linux 计算节点独立子进程实测。',
      'kpi.k1Label': '水平单调暖算子',
      'kpi.k1Sub': 'N320→F480 137L (27.09s → 0.388s)',
      'kpi.k2Label': 'APACHE F64 垂直插值',
      'kpi.k2Sub': 'u,v,q 与 Fortran 0.0 比特一致',
      'kpi.k3Label': '峰值内存降幅',
      'kpi.k3Sub': '32.1 GiB → 1.68 GiB (原生 f32)',
      'kpi.k4Label': '基准校验通过',
      'kpi.k4Sub': '375 组比对 0 个 float64 异常点',
      'btab.workload': '实测工作负载（ERA5 137L）',
      'btab.fortran': 'Fortran / 对照基线',
      'btab.rust': '纯 Rust FullPos',
      'btab.speedup': '加速比 / 内存',
      'btab.parity': '数值对齐精度',
      'eye.code': '04 / 代码示例',
      'eye.codeMeta': '谱空间 · 水平插值 · 垂直诊断 · 流式规划',
      'code.title': '简洁优雅的 <span class="accent">Python 工作流。</span>',
      'code.lead': '直观的 xarray 访问器、零拷贝 NumPy 核心与内存安全 Zarr v3 流式调度。',
      'tab.spectral': '谱变换 &amp; HEALPix',
      'tab.horizontal': '水平 &amp; 海陆掩膜',
      'tab.vertical': '垂直插值 &amp; 强对流',
      'tab.msf': '流函数 &amp; 垂直速度',
      'tab.streaming': '流式计算 &amp; v0.4.1',
      'tab.gribx': 'gribx 读写联动',
      'btn.copy': '复制',
      'btn.copied': '已复制',
      'eye.domains': '05 / 领域架构与图谱',
      'eye.domainsMeta': '五大 RUST CRATE · OPENIFS + MIR + OCEAN',
      'dom.title': '五个 Crate，<span class="accent">凝聚单轮。</span>',
      'dom.lead': '模块化纯 Rust 架构全面覆盖 OpenIFS CY49R1、ECMWF MIR 1.30.2、HEALPix 与海洋多垂直坐标。',
      'dom.crateHead': 'RUST 工作区与 PYTHON 接口层',
      'dom.guideHead': '专题文档与实测报告',
      'dom.atlasEyebrow': '交互式架构全景图谱',
      'dom.atlasTitle': '深入探索 FullPos 与 OpenIFS CY49R1 / MIR 1.30.2 的每一枚核心算子',
      'dom.atlasDesc': '在交互式架构图谱中实时检视所有已实现算子、跨层依赖与覆盖状态。',
      'dom.atlasBtn': '打开交互架构图谱 ↗',
      'eye.getit': '06 / 快速安装',
      'eye.getitMeta': 'PYPI · 30 预编译轮子 · APACHE-2.0',
      'get.title': '数秒内 <span class="accent">安装就绪。</span>',
      'get.lead': '免编译、免配置 C/Fortran 环境，开箱即享 30 个全平台预编译轮子。',
      'get.pkgHead': 'PYTHON 安装包',
      'get.extraDesc': '可选扩展：<code>pip install &quot;fullpos[io]&quot;</code>（netCDF4 + h5netcdf）以及纯 Rust GRIB 伴侣库 <code>pip install &quot;gribx&gt;=0.5.0&quot;</code>。',
      'get.resHead': '相关资源',
      'get.resDesc': '前往交互架构图谱、版本变更日志、精度审计报告及 GitHub / PyPI 发布页查阅详情。',
      'get.atlasBtn': '交互架构图谱 ↗',
      'get.repoBtn': 'GITHUB 仓库 ↗',
      'foot.copy': 'FULLPOS · APACHE-2.0 · OPENIFS CY49R1 + MIR',
      'foot.atlas': '架构图谱',
      'foot.val': '验证报告',
      'foot.issues': '问题反馈'
    }
  };

  var CODE_SNIPPETS = {
    spectral: {
      code: [
        'import xarray as xr',
        'from fullpos import Regridder, regrid, helmholtz_decomposition',
        '',
        'ds = xr.open_dataset("era5_o320.grib2", engine="gribx")',
        '',
        '# T_L spectral regridding onto O480 or nested HEALPix grids',
        'out_o480 = regrid(ds["t"].isel(time=0), target_grid="O480", chunk_size=64)',
        'out_hp   = regrid(ds["t"].isel(time=0), target_grid="H64", ntrunc=255)',
        '',
        '# Reuse precomputed Legendre & FFT plans across timesteps',
        'regridder = Regridder.from_dataarray(ds["t"], target_grid="F480")',
        't_f480 = regridder.regrid_data_array(ds["t"])',
        '',
        '# Exact rotational + divergent wind decomposition up to explicit ntrunc',
        'helm = helmholtz_decomposition(ds["u"], ds["v"], grid="F480", ntrunc=639)'
      ].join('\n'),
      footEn: 'Powered by faer DGEMM Legendre quadrature and realfft per-ring FFTs with explicit ntrunc and native HEALPix SH support.',
      footZh: '底层采用 faer DGEMM 勒让德正交与 realfft 分环 FFT，支持显式截断波数 ntrunc 及原生 HEALPix 球谐变换。'
    },
    horizontal: {
      code: [
        'from fullpos import horizontal_interpolate, masked_surface_interpolate, conservative_interpolate',
        '',
        '# Monotonic 12-point quadratic interpolation with SLEXTPOL North Pole halo',
        'q_f480 = horizontal_interpolate(',
        '    model_ds, source_grid="N320", target_grid="F480",',
        '    method="quadratic12_monotonic", polar_mode="slextpol", variables=["q"]',
        ')',
        '',
        '# Land-sea-mask aware coastal SST post-processing (SUHOW/LSM)',
        'sst_f480 = masked_surface_interpolate(',
        '    sst_ds["sst"], land_sea_mask=lsm_src, source_grid="O320", target_grid="F480", kind="sea"',
        ')',
        '',
        '# 2nd-order + FCT/CAAS mass-conserving positive-definite remapping',
        'precip_ll = conservative_interpolate(',
        '    precip_hp, source_grid="H128", target_grid="LL0.25", order=2, fct="caas"',
        ')'
      ].join('\n'),
      footEn: 'Supports bilinear, quadratic12_monotonic, WENO, FiniteElement (ORCA), SphereKdTree KNN/Voronoi, 2nd-order conservative/FCT, and .fpw mmap weights.',
      footZh: '支持双线性、单调 12 点二次、WENO、ORCA 有限元、KNN/Voronoi、二阶守恒 + FCT/CAAS 以及 .fpw 持久化权重缓存。'
    },
    vertical: {
      code: [
        'from fullpos import (',
        '    vertical_interpolate, diagnose_msl, diagnose_cape_cin, diagnose_tropopause',
        ')',
        '',
        '# OpenIFS CY49R1 APACHE/LESCALE model eta -> isobaric pressure (Pa)',
        'out_p = vertical_interpolate(',
        '    ds, target="pressure", levels=[20000.0, 50000.0, 85000.0, 100000.0],',
        '    variables=["t", "u", "v", "q"], surface_pressure=surface_ds["sp"]',
        ')',
        '',
        '# Exact CY49R1 PP-chain severe weather & thermodynamic diagnostics',
        'mslp = diagnose_msl(sp, orography_geopotential=z_sfc, temperature=t_ml)',
        'trop = diagnose_tropopause(t_ml, pressure=p_ml)',
        'cape = diagnose_cape_cin(t_ml, q_ml, pressure=p_ml, parcel="most_unstable")'
      ].join('\n'),
      footEn: 'Uses authentic OpenIFS CY49R1 moist GPRCP recurrences (RA = 6,371,229 m, RKAPPA = 2/7) with zero-copy GIL release across 137L ERA5 columns.',
      footZh: '严格采用 OpenIFS CY49R1 湿气体 GPRCP 递推公式与物理常数（RA=6,371,229 m），无 GIL 阻塞高速处理 137 层全球剖面。'
    },
    msf: {
      code: [
        'from fullpos import column_cumsum, mass_streamfunction, vertical_velocity, ThermodynamicConstants',
        '',
        '# Prefix-free cumulative pressure-weighted column integral',
        'iv_q = column_cumsum(',
        '    ds["q"], hybrid_coefficients=(ak, bk), surface_pressure=surface_ds["sp"], direction="top_down"',
        ')',
        '',
        '# Native 7-grid Hadley / Walker overturning mass streamfunction',
        'psi_hadley = mass_streamfunction(',
        '    ds["v"], grid="O320", axis="meridional",',
        '    hybrid_coefficients=(ak, bk), surface_pressure=surface_ds["sp"],',
        '    target_pressures=[100000.0, 85000.0, 50000.0, 20000.0]',
        ')',
        '',
        '# Continuity-equation vertical velocity (omega / w / sigma_dot)',
        'omega = vertical_velocity(',
        '    u=ds["u"], v=ds["v"], grid="F480", ntrunc=639,',
        '    hybrid_coefficients=(ak, bk), surface_pressure=surface_ds["sp"],',
        '    output="omega", constants=ThermodynamicConstants(g=9.81)',
        ')'
      ].join('\n'),
      footEn: 'Computes Hadley & Walker overturning cells across 7 native grid families without intermediate 3D horizontal regridding.',
      footZh: '支持在 7 类原生网格上直接计算 Hadley 与 Walker 经/纬向质量流函数，无需分配庞大三维中间重网格数组。'
    },
    streaming: {
      code: [
        'from fullpos import (',
        '    PlannerPolicy, RuntimeConfig, runtime_config,',
        '    StreamingBudgetAccumulator, plan_stream_regrid, plan_vertical_chunk_levels',
        ')',
        '',
        '# Configure dynamic memory planner & runtime caches without wheel recompilation (v0.4.1)',
        'policy = PlannerPolicy(headroom_fraction=0.75, low_ram_ceiling_bytes=16 * 1024**3)',
        '',
        'with runtime_config(plan_cache_capacity=64):',
        '    plan = plan_stream_regrid("era5_o320.zarr", target_grid="LL0.25", max_mem="auto", policy=policy)',
        '    ds_out = plan.execute()',
        '',
        '# O(1) bounded-memory cross-chunk 17-moment energy budget streaming',
        'acc = StreamingBudgetAccumulator.hybrid(ak, bk, surface_ds["sp"], formulation="coupled")',
        'pool_plan = plan_vertical_chunk_levels(acc, task_count=16, max_mem="auto", policy=policy)'
      ].join('\n'),
      footEn: 'Co-sizes chunk wavefronts, OS/cgroup/Slurm/PBS worker pools, and live RSS hysteresis automatically while keeping zero-config defaults bit-identical.',
      footZh: '支持 OS / cgroup / Slurm / PBS 内存感知与 RSS 闭环迟滞控流，默认零配置保持零额外开销。'
    },
    gribx: {
      code: [
        'import gribx',
        'import xarray as xr',
        'from fullpos import backend_info, doctor, regrid',
        '',
        'assert doctor()["ok"], backend_info()',
        '',
        '# Zero-C GRIB2 read via gribx (>=0.5.0) directly into FullPos',
        'ds = xr.open_dataset(',
        '    "era5_o320.grib2.zst", engine="gribx",',
        '    backend_kwargs={"filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"}, "cf_grid_mapping": True}',
        ')',
        'out_f480 = regrid(ds["t"].isel(time=0), target_grid="F480", chunk_size=64)',
        '',
        '# Stream directly back to CCSDS-compressed GRIB2 with zero eccodes',
        'gribx.to_grib(out_f480, "t_f480.grib2", packing="ccsds")'
      ].join('\n'),
      footEn: 'Pairs cleanly with skyborn-org/gribx (>=0.5.0) for zero-eccodes end-to-end GRIB1/GRIB2 workflows and CF-1.8 grid_mapping hygiene.',
      footZh: '与 pure-Rust GRIB 引擎 gribx (>=0.5.0) 无缝协同，打造全程零 ecCodes / Fortran 依赖的 GRIB1/GRIB2 端到端管线。'
    }
  };

  var state = {
    lang: 'en',
    theme: document.documentElement.getAttribute('data-theme') || 'light',
    tab: 'spectral',
    activeSectionIdx: 0
  };

  var desktopMQ = window.matchMedia ? window.matchMedia('(min-width: 1024px)') : null;
  var isDraggingRuler = false;

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightPython(src) {
    return src
      .split('\n')
      .map(function (line) {
        var commentIdx = -1;
        var inQuote = false;
        var quoteChar = '';
        for (var i = 0; i < line.length; i++) {
          var ch = line[i];
          if (inQuote) {
            if (ch === quoteChar && line[i - 1] !== '\\') {
              inQuote = false;
            }
          } else {
            if (ch === '"' || ch === "'") {
              inQuote = true;
              quoteChar = ch;
            } else if (ch === '#') {
              commentIdx = i;
              break;
            }
          }
        }
        var codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
        var cmtPart = commentIdx >= 0 ? line.slice(commentIdx) : '';

        var html = escapeHtml(codePart)
          .replace(/(&quot;|")([^"]*?)(\1)|'([^']*?)'/g, function (m) {
            return '<span class="syn-str">' + m + '</span>';
          })
          .replace(/\b(import|from|as|for|in|if|with|assert|True|False|None)\b/g, '<span class="syn-kw">$1</span>')
          .replace(/\b(open_dataset|regrid|regrid_data_array|from_dataarray|helmholtz_decomposition|horizontal_interpolate|masked_surface_interpolate|conservative_interpolate|vertical_interpolate|diagnose_msl|diagnose_cape_cin|diagnose_tropopause|column_cumsum|mass_streamfunction|vertical_velocity|plan_stream_regrid|plan_vertical_chunk_levels|runtime_config|execute|hybrid|to_grib|doctor|backend_info|isel|Regridder|PlannerPolicy|RuntimeConfig|StreamingBudgetAccumulator|ThermodynamicConstants)\b/g, '<span class="syn-fn">$1</span>');

        if (cmtPart) {
          html += '<span class="syn-cmt">' + escapeHtml(cmtPart) + '</span>';
        }
        return html;
      })
      .join('\n');
  }

  function applyTheme(theme) {
    state.theme = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', state.theme);
    try {
      localStorage.setItem('fullpos-theme', state.theme);
    } catch (e) {}

    var isDark = state.theme === 'dark';
    var heroBanner = document.getElementById('hero-banner');
    if (heroBanner) {
      heroBanner.src = (isDark ? 'assets/fullpos-banner-dark.svg' : 'assets/fullpos-banner.svg') + '?v=0.4.1';
    }
    var benchPlate = document.getElementById('bench-plate');
    if (benchPlate) {
      benchPlate.src = isDark ? 'assets/benchmarks-dark.svg' : 'assets/benchmarks.svg';
    }
    var pipePlate = document.getElementById('pipeline-plate');
    if (pipePlate) {
      pipePlate.src = isDark ? 'assets/pipeline-and-kernels-dark.svg' : 'assets/pipeline-and-kernels.svg';
    }
    var capPlate = document.getElementById('cap-plate');
    if (capPlate) {
      capPlate.src = isDark ? 'assets/capabilities-dark.svg' : 'assets/capabilities.svg';
    }

    var icon = document.getElementById('theme-icon');
    if (icon) {
      icon.textContent = isDark ? '☀' : '◐';
    }
  }

  function applyLanguage(lang) {
    state.lang = lang === 'zh' ? 'zh' : 'en';
    document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';

    var nodes = document.querySelectorAll('[data-i18n]');
    var dict = I18N[state.lang];
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute('data-i18n');
      if (dict[key] !== undefined) {
        nodes[i].innerHTML = dict[key];
      }
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn && zhBtn) {
      enBtn.classList.toggle('is-active', state.lang === 'en');
      zhBtn.classList.toggle('is-active', state.lang === 'zh');
    }

    renderCodeTab(state.tab);
    updateRulerLabelsLanguage();
  }

  function renderCodeTab(tabName) {
    if (!CODE_SNIPPETS[tabName]) {
      tabName = 'spectral';
    }
    state.tab = tabName;

    var tabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < tabs.length; i++) {
      var active = tabs[i].getAttribute('data-tab') === tabName;
      tabs[i].classList.toggle('is-active', active);
      tabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
    }

    var snippet = CODE_SNIPPETS[tabName];
    var display = document.getElementById('code-display');
    var foot = document.getElementById('code-foot');
    if (display) {
      display.innerHTML = highlightPython(snippet.code);
    }
    if (foot) {
      foot.textContent = state.lang === 'zh' ? snippet.footZh : snippet.footEn;
    }
  }

  function copyWithFeedback(btn, text) {
    if (!btn || !text) {
      return;
    }
    var orig = I18N[state.lang]['btn.copy'];
    var copied = I18N[state.lang]['btn.copied'];
    function flash() {
      btn.textContent = copied;
      window.setTimeout(function () {
        btn.textContent = I18N[state.lang]['btn.copy'] || orig;
      }, 1400);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(flash, flash);
    } else {
      flash();
    }
  }

  /* ========================================================================
     Interactive Right-Hand Vertical Scroll Ruler
     ======================================================================== */

  var rulerState = {
    normalPxPerPct: 64,
    currentPxPerPct: 64,
    targetPxPerPct: 64,
    pad: 14,
    topbarH: 48,
    zoomRaf: 0,
    scrollIdleTimer: 0,
    isScrubbing: false,
    activePointerId: null,
    digits: [],
    sectionMarks: [],
    sectionProgs: [],
    anchorBtns: []
  };

  function buildOdometer() {
    var odo = document.getElementById('ruler-odometer');
    if (!odo) {
      return;
    }
    odo.innerHTML = '';
    rulerState.digits = [];

    for (var col = 0; col < 3; col++) {
      var box = document.createElement('span');
      box.className = 'odo-digit';
      var strip = document.createElement('span');
      strip.className = 'odo-strip';
      for (var n = 0; n <= 9; n++) {
        var cell = document.createElement('span');
        cell.textContent = String(n);
        strip.appendChild(cell);
      }
      box.appendChild(strip);
      odo.appendChild(box);
      rulerState.digits.push(strip);
    }

    var pct = document.createElement('span');
    pct.textContent = '%';
    odo.appendChild(pct);
  }

  function setOdometer(pctInt) {
    var clamped = Math.max(0, Math.min(100, pctInt));
    var str = String(clamped).padStart(3, '0');
    for (var i = 0; i < 3; i++) {
      var digit = parseInt(str[i], 10);
      if (rulerState.digits[i]) {
        rulerState.digits[i].style.transform = 'translateY(' + (-digit * 12) + 'px)';
      }
    }
  }

  function buildRulerTape() {
    var tape = document.getElementById('ruler-tape');
    if (!tape) {
      return;
    }
    tape.innerHTML = '';
    rulerState.sectionMarks = [];

    tape.style.setProperty('--ruler-step', rulerState.currentPxPerPct.toFixed(3) + 'px');
    tape.style.height = (100 * rulerState.currentPxPerPct + 40) + 'px';

    for (var i = 0; i <= 100; i++) {
      var isMajor = i % 5 === 0;
      var tick = document.createElement('div');
      tick.className = 'ruler-tick ' + (isMajor ? 'ruler-tick--major' : 'ruler-tick--minor');
      tick.style.setProperty('--i', String(i));

      if (isMajor) {
        var num = document.createElement('span');
        num.className = 'ruler-tick-num';
        num.textContent = String(i);
        tick.appendChild(num);
      }
      tape.appendChild(tick);
    }

    for (var s = 0; s < SECTIONS.length; s++) {
      var mark = document.createElement('div');
      mark.className = 'ruler-section-mark';
      tape.appendChild(mark);
      rulerState.sectionMarks.push(mark);
    }
  }

  function buildRulerLabels() {
    var container = document.getElementById('ruler-labels');
    if (!container) {
      return;
    }
    container.innerHTML = '';
    rulerState.anchorBtns = [];

    for (var i = 0; i < SECTIONS.length; i++) {
      (function (idx, sec) {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'ruler-anchor';
        btn.setAttribute('data-section-target', sec.id);
        btn.textContent = state.lang === 'zh' ? sec.zh : sec.en;
        btn.addEventListener('pointerdown', function (e) {
          if (e.button !== 0) {
            return;
          }
          e.preventDefault();
          var startY = e.clientY;
          var promoted = false;
          var rulerEl = document.getElementById('scroll-ruler');
          var holdTimer = window.setTimeout(function () {
            promoted = true;
            enterScrubMode(e.pointerId, rulerEl || btn);
            scrollFromPointer(startY);
          }, 180);

          function onMove(ev) {
            if (!promoted && Math.abs(ev.clientY - startY) >= 5) {
              promoted = true;
              window.clearTimeout(holdTimer);
              enterScrubMode(ev.pointerId, rulerEl || btn);
            }
            if (promoted) {
              scrollFromPointer(ev.clientY);
            }
          }

          function onUp() {
            window.clearTimeout(holdTimer);
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
            window.removeEventListener('pointercancel', onUp);
            if (promoted) {
              exitScrubMode();
            } else {
              var target = document.getElementById(sec.id);
              if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }
            }
          }

          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onUp);
          window.addEventListener('pointercancel', onUp);
        });
        container.appendChild(btn);
        rulerState.anchorBtns.push(btn);
      })(i, SECTIONS[i]);
    }
  }

  function updateRulerLabelsLanguage() {
    for (var i = 0; i < rulerState.anchorBtns.length; i++) {
      var sec = SECTIONS[i];
      rulerState.anchorBtns[i].textContent = state.lang === 'zh' ? sec.zh : sec.en;
    }
  }

  function getMaxScroll() {
    return Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  }

  function updateSectionMarks() {
    var maxScroll = getMaxScroll();
    var offset = 84;
    var track = document.getElementById('ruler-track');
    var trackH = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    var pad = rulerState.pad;
    var usable = Math.max(1, trackH - 2 * pad);
    var minY = rulerState.topbarH + 20;
    var maxY = window.innerHeight - 20;
    var lastY = minY - 28;

    rulerState.sectionProgs = [];
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      var mark = rulerState.sectionMarks[i];
      var btn = rulerState.anchorBtns[i];
      if (!el || !mark) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY - (i === 0 ? 48 : offset);
      var prog = Math.max(0, Math.min(1, top / maxScroll));
      rulerState.sectionProgs[i] = prog;
      mark.style.setProperty('--prog', prog.toFixed(6));

      if (btn) {
        var rawY = rulerState.topbarH + pad + prog * usable;
        var y = Math.max(minY, Math.max(lastY + 28, Math.min(maxY, rawY)));
        lastY = y;
        btn.style.setProperty('--scrub-y', y.toFixed(1) + 'px');
      }
    }
  }

  function updateActiveSection() {
    var probe = window.scrollY + 140;
    var activeIdx = 0;
    for (var i = 0; i < SECTIONS.length; i++) {
      var el = document.getElementById(SECTIONS[i].id);
      if (!el) {
        continue;
      }
      var top = el.getBoundingClientRect().top + window.scrollY;
      if (probe >= top) {
        activeIdx = i;
      }
    }
    state.activeSectionIdx = activeIdx;

    var navLinks = document.querySelectorAll('.nav-link');
    for (var n = 0; n < navLinks.length; n++) {
      var isMatch = navLinks[n].getAttribute('data-section') === SECTIONS[activeIdx].id;
      navLinks[n].classList.toggle('is-active', isMatch);
    }

    for (var b = 0; b < rulerState.anchorBtns.length; b++) {
      var btn = rulerState.anchorBtns[b];
      btn.classList.toggle('is-active', b === activeIdx);
      btn.classList.toggle('is-split-bottom', b === activeIdx + 1);
    }
  }

  function getOverviewPxPerPct() {
    var track = document.getElementById('ruler-track');
    var H = (track && track.clientHeight) || Math.max(240, window.innerHeight - rulerState.topbarH);
    return Math.max(2.0, (H - 2 * rulerState.pad) / 100);
  }

  function updateRuler() {
    if (!desktopMQ || !desktopMQ.matches) {
      return;
    }

    var track = document.getElementById('ruler-track');
    var needle = document.getElementById('ruler-needle');
    var tape = document.getElementById('ruler-tape');
    var band = document.getElementById('ruler-viewport-band');
    var rulerEl = document.getElementById('scroll-ruler');
    if (!track || !needle || !tape || !band || !rulerEl) {
      return;
    }

    var maxScroll = getMaxScroll();
    var p = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    var trackH = track.clientHeight || Math.max(240, window.innerHeight - rulerState.topbarH);
    var usable = Math.max(1, trackH - 2 * rulerState.pad);

    var y = rulerState.pad + p * usable;
    needle.style.top = y.toFixed(1) + 'px';

    var step = rulerState.currentPxPerPct;
    tape.style.setProperty('--ruler-step', step.toFixed(3) + 'px');
    tape.style.height = (100 * step + 40) + 'px';
    tape.style.transform = 'translateY(' + (y - 100 * p * step).toFixed(2) + 'px)';

    var viewFrac = Math.min(1, window.innerHeight / Math.max(window.innerHeight, document.documentElement.scrollHeight));
    var bandH = Math.max(20, Math.min(usable, viewFrac * 100 * step));
    band.style.top = Math.max(0, Math.min(trackH - bandH, y - bandH * p)).toFixed(1) + 'px';
    band.style.height = bandH.toFixed(1) + 'px';

    var pctInt = Math.round(p * 100);
    setOdometer(pctInt);
    rulerEl.setAttribute('aria-valuenow', String(pctInt));
    updateActiveSection();
  }

  function stepZoom() {
    var diff = rulerState.targetPxPerPct - rulerState.currentPxPerPct;
    if (Math.abs(diff) < 0.08) {
      rulerState.currentPxPerPct = rulerState.targetPxPerPct;
      rulerState.zoomRaf = 0;
      updateRuler();
      return;
    }
    rulerState.currentPxPerPct += diff * 0.28;
    updateRuler();
    rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
  }

  function animateZoomTo(target) {
    rulerState.targetPxPerPct = target;
    if (!rulerState.zoomRaf) {
      rulerState.zoomRaf = window.requestAnimationFrame(stepZoom);
    }
  }

  function enterScrubMode(pointerId, captureEl) {
    if (rulerState.isScrubbing) {
      return;
    }
    rulerState.isScrubbing = true;
    isDraggingRuler = true;
    rulerState.activePointerId = pointerId;
    if (captureEl && captureEl.setPointerCapture && pointerId != null) {
      try { captureEl.setPointerCapture(pointerId); } catch (e) {}
    }
    document.documentElement.setAttribute('data-ruler-scrub', 'on');
    document.documentElement.classList.add('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.add('is-dragging');
    }
    animateZoomTo(getOverviewPxPerPct());
  }

  function exitScrubMode(captureEl) {
    if (!rulerState.isScrubbing) {
      return;
    }
    rulerState.isScrubbing = false;
    isDraggingRuler = false;
    if (captureEl && captureEl.releasePointerCapture && rulerState.activePointerId != null) {
      try { captureEl.releasePointerCapture(rulerState.activePointerId); } catch (e) {}
    }
    rulerState.activePointerId = null;
    document.documentElement.removeAttribute('data-ruler-scrub');
    document.documentElement.classList.remove('is-ruler-scrubbing');
    var rulerEl = document.getElementById('scroll-ruler');
    if (rulerEl) {
      rulerEl.classList.remove('is-dragging');
    }
    animateZoomTo(rulerState.normalPxPerPct);
  }

  function scrollFromPointer(clientY) {
    var track = document.getElementById('ruler-track');
    if (!track) {
      return;
    }
    var rect = track.getBoundingClientRect();
    var pad = rulerState.pad;
    var usable = Math.max(1, rect.height - 2 * pad);
    var rel = Math.max(0, Math.min(1, (clientY - rect.top - pad) / usable));
    window.scrollTo({
      top: rel * getMaxScroll(),
      behavior: 'auto'
    });
    updateRuler();
  }

  function bindRulerEvents() {
    var rulerEl = document.getElementById('scroll-ruler');
    if (!rulerEl) {
      return;
    }

    rulerEl.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) {
        return;
      }
      e.preventDefault();
      enterScrubMode(e.pointerId, rulerEl);
      scrollFromPointer(e.clientY);
    });

    rulerEl.addEventListener('pointermove', function (e) {
      if (isDraggingRuler) {
        scrollFromPointer(e.clientY);
      }
    });

    function stopDrag() {
      exitScrubMode(rulerEl);
    }

    rulerEl.addEventListener('pointerup', stopDrag);
    rulerEl.addEventListener('pointercancel', stopDrag);
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('blur', stopDrag);

    rulerEl.addEventListener('keydown', function (e) {
      var step = 0;
      if (e.key === 'ArrowDown') {
        step = 120;
      } else if (e.key === 'ArrowUp') {
        step = -120;
      } else if (e.key === 'PageDown') {
        step = window.innerHeight * 0.85;
      } else if (e.key === 'PageUp') {
        step = -window.innerHeight * 0.85;
      } else if (e.key === 'Home') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
        e.preventDefault();
        return;
      } else if (e.key === 'End') {
        window.scrollTo({ top: getMaxScroll(), behavior: 'smooth' });
        e.preventDefault();
        return;
      }
      if (step !== 0) {
        e.preventDefault();
        window.scrollBy({ top: step, behavior: 'smooth' });
      }
    });
  }

  function init() {
    applyTheme(state.theme);
    buildOdometer();
    buildRulerTape();
    buildRulerLabels();
    applyLanguage(state.lang);

    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        applyTheme(state.theme === 'dark' ? 'light' : 'dark');
      });
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn) {
      enBtn.addEventListener('click', function () { applyLanguage('en'); });
    }
    if (zhBtn) {
      zhBtn.addEventListener('click', function () { applyLanguage('zh'); });
    }

    var codeTabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < codeTabs.length; i++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          renderCodeTab(btn.getAttribute('data-tab'));
        });
      })(codeTabs[i]);
    }

    var copyCodeBtn = document.getElementById('copy-code-btn');
    if (copyCodeBtn) {
      copyCodeBtn.addEventListener('click', function () {
        var snippet = CODE_SNIPPETS[state.tab];
        copyWithFeedback(copyCodeBtn, snippet ? snippet.code : '');
      });
    }

    var copyInstallBtn = document.getElementById('copy-install-btn');
    if (copyInstallBtn) {
      copyInstallBtn.addEventListener('click', function () {
        var cmd = document.getElementById('install-cmd');
        copyWithFeedback(copyInstallBtn, cmd ? cmd.textContent : 'pip install fullpos');
      });
    }

    bindRulerEvents();
    updateSectionMarks();
    updateRuler();

    var rafPending = false;
    function scheduleUpdate() {
      if (rafPending) {
        return;
      }
      rafPending = true;
      window.requestAnimationFrame(function () {
        rafPending = false;
        updateRuler();
      });
    }

    window.addEventListener('scroll', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.setAttribute('data-ruler-scrolling', 'on');
        window.clearTimeout(rulerState.scrollIdleTimer);
        rulerState.scrollIdleTimer = window.setTimeout(function () {
          document.documentElement.removeAttribute('data-ruler-scrolling');
        }, 650);
      }
      scheduleUpdate();
    }, { passive: true });
    window.addEventListener('resize', function () {
      updateSectionMarks();
      scheduleUpdate();
    }, { passive: true });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
