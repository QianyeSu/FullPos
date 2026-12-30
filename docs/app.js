/* ==========================================================================
   FullPos Docs — Theme Switcher, Bilingual EN/中文, Code Tabs &
   Interactive Right-Hand Vertical Scroll Ruler
   Apache-2.0
   ========================================================================== */

(function () {
  'use strict';

  var SECTIONS = [];

  function collectSections() {
    SECTIONS = [];
    var els = document.querySelectorAll('main section[id][data-anchor-label]');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      SECTIONS.push({
        id: el.id,
        en: el.getAttribute('data-anchor-label') || el.id.toUpperCase(),
        zh: el.getAttribute('data-anchor-label-zh') || el.getAttribute('data-anchor-label') || el.id.toUpperCase()
      });
    }
  }

  var I18N = {
    en: {
      'nav.fullpos': 'FULLPOS',
      'nav.highlights': 'HIGHLIGHTS',
      'nav.benchmarks': 'BENCHMARKS',
      'nav.code': 'CODE',
      'nav.tutorials': 'TUTORIALS',
      'nav.domains': 'DOMAINS',
      'nav.getit': 'GET IT',
      'nav.atlas': 'ATLAS',
      'eye.fullpos': '01 / FULLPOS',
      'eye.fullposMeta': 'PURE RUST · OPENIFS CY49R1 / CY50R1 · V0.8.1',
      'hero.title': 'Atmospheric post-processing, <span class="accent">compiled to Rust.</span>',
      'hero.sub': 'Standalone OpenIFS CY49R1/CY50R1 FULLPOS, ecTrans spectral transforms, atmospheric physics (17 modules), and MIR horizontal/conservative remapping in one &le; 9.50 MiB Python wheel (7.20 MiB Linux x86_64 cp312). Transform T<sub>L</sub> spherical harmonics, terrain-following η model columns, regular Gaussian, and nested HEALPix grids into pressure/isentropic/PV fields at up to 95.7× speedups and −94.8% peak memory—with zero Fortran, C, FIAT, OpenBLAS, or MPI installs.',
      'hero.ctaInstall': 'PIP INSTALL FULLPOS',
      'hero.ctaAtlas': 'ARCHITECTURE ATLAS ↗',
      'hero.ctaGithub': 'VIEW ON GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · 30 BINARY WHEELS · PYTHON 3.10–3.15 · LINUX · MACOS · WINDOWS',
      'promo.label': 'OVERVIEW FILM · 8-ACT ARCHITECTURE WALKTHROUGH',
      'promo.meta': '1080P · 60 FPS · 00:30 · AUDIO',
      'promo.cap': '30-second visual tour of FullPos: from OpenIFS CY49R1 / ecTrans spectral &amp; vertical APACHE physics to MIR conservative remapping, real 1979-01 ERA5 137L benchmarks (95.7× speedup, −94.8% peak RSS), and O(1) Zarr v3 streaming.',
      'eye.highlights': '02 / HIGHLIGHTS',
      'eye.highlightsMeta': 'ZERO FORTRAN · BIT-EXACT PARITY',
      'hl.title': 'Model physics, <span class="accent">zero C glue.</span>',
      'hl.lead': 'Five pure-Rust crates engineered to replace gfortran/ecTrans/FIAT chains with deterministic speed.',
      'hl.c1Title': 'Standalone Binary Wheel',
      'hl.c1Desc': 'Single &le; 9.50 MiB extension (fullpos._fullpos_rs; 7.20 MiB Linux x86_64 cp312, 7.14 MiB Windows x86_64 cp312) across 30 wheels (Linux x86_64/aarch64, macOS arm64/x86_64, Windows) with zero Fortran, C, OpenBLAS, or MPI runtime dependencies.',
      'hl.c2Title': 'Spectral T<sub>L</sub> &amp; HEALPix SH',
      'hl.c2Desc': 'faer DGEMM Legendre quadrature + realfft transforms up to explicit ntrunc (T639 on F480), Helmholtz decomposition, Cesaro/KE spectra, HEALPix SH, LAM Boyd E-zone, and Schmidt stretched transforms.',
      'hl.c3Title': 'MIR Horizontal &amp; Conservative',
      'hl.c3Desc': 'SUHOW/FPINT/WENO/LSM surface masking, 1st/2nd-order &amp; FCT/CAAS positive-definite conservative remapping, SphereKdTree KNN/Voronoi, FiniteElement, NablaFilter FVM, Arakawa-C, Cubed-Sphere, and .fpw mmap weights.',
      'hl.c4Title': 'APACHE / LESCALE &amp; Calculus',
      'hl.c4Desc': 'Exact OpenIFS CY49R1/CY50R1 moist GPRCP vertical interpolation (P, θ, H, PV), 927 PORO1!=PORO2, CY50R1 VFE &amp; LAQMLIMITER, PPM conservative remap, SL3D trajectories, CAPE/CIN/SRH/MSLP/tropopause, adiab dynamics, column_cumsum, 7-grid mass_streamfunction, and vertical_velocity.',
      'hl.c5Title': 'Open Governance &amp; Physics',
      'hl.c5Desc': 'All 17 CY49R1/CY50R1 physics submodules (PBL, RADVIS/sea-fog, CAMS/EQSAM4clim, convection/lightning, GWD, ACRANEB/McICA, 2024 CAT/MWT EDR) plus PlannerPolicy, RuntimeConfig, and validated *Constants/*Config bundles without recompiling wheels.',
      'hl.c6Title': 'O(1) Streaming &amp; gribx I/O',
      'hl.c6Desc': 'Zarr v3 / Icechunk chunk-aligned stream_regrid (~395 MiB flat RSS), cross-chunk StreamingBudgetAccumulator (18 moments), co-sized ProcessPoolExecutor plans, PEP 561 .pyi + .fp xarray accessor, and seamless gribx>=0.5.0 GRIB I/O.',
      'eye.benchmarks': '03 / BENCHMARKS',
      'eye.benchmarksMeta': '1979-01 ERA5 137L · 28 THREADS · VMHWM',
      'bench.title': 'Up to 95.7× faster. <span class="accent">−94.8% RSS.</span>',
      'bench.lead': 'Measured on real 1979-01 ERA5 137-level data (T639 / N320 542,080 cols → F480 / 37P) on a 40-core Linux HPC compute node.',
      'kpi.k1Label': 'HORIZ MONO F64',
      'kpi.k1Sub': 'N320→F480 137L (27.1s → 0.28s)',
      'kpi.k2Label': 'VERT APACHE F64',
      'kpi.k2Sub': 'u,v,q 0.0 bit-exact vs Fortran',
      'kpi.k3Label': 'PEAK RSS SAVING',
      'kpi.k3Sub': '32.1 GiB → 1.68 GiB native f32',
      'kpi.k4Label': 'GOLDEN ORACLE AUDIT',
      'kpi.k4Sub': '0 unexpected float64 outliers',
      'bench.viewBars': 'VISUAL BARS',
      'bench.viewTable': 'EXACT TABLE',
      'bench.precF64': 'FLOAT64',
      'bench.precF32': 'FLOAT32',
      'bench.studioFoot': 'Real 1979-01 ERA5 137L (542,080 cols) · Fresh Linux HPC subprocesses · Kernel VmHWM · 28 threads · Lower memory &amp; higher speedup are better.',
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
      'tab.streaming': 'Streaming &amp; Config',
      'tab.gribx': 'gribx I/O',
      'btn.copy': 'COPY',
      'btn.copied': 'COPIED',
      'eye.domains': '05 / DOMAINS &amp; ATLAS',
      'eye.domainsMeta': '5 RUST CRATES · OPENIFS + MIR + OCEAN',
      'dom.title': 'Five crates, <span class="accent">one wheel.</span>',
      'dom.lead': 'Modular pure-Rust architecture spanning OpenIFS CY49R1/CY50R1, ECMWF MIR 2.0, HEALPix, atmospheric physics, and coupled ocean coordinates.',
      'dom.crateHead': 'RUST WORKSPACE &amp; PYTHON LAYER',
      'dom.guideHead': 'DOMAIN GUIDES &amp; REPORTS',
      'dom.tutKey': 'Tutorials Gallery',
      'dom.tutLink': 'docs/tutorials.html — 14 Executed ERA5 &amp; ORAS5 Notebooks →',
      'dom.atlasEyebrow': 'INTERACTIVE ARCHITECTURE ATLAS &amp; TUTORIALS',
      'dom.atlasTitle': 'Explore every FullPos kernel vs OpenIFS CY49R1/CY50R1 &amp; MIR 2.0',
      'dom.atlasDesc': 'Inspect all implemented algorithms, cross-crate dependencies, and 14 end-to-end executed Jupyter notebook tutorials.',
      'dom.tutBtn': 'TUTORIALS GALLERY →',
      'dom.atlasBtn': 'OPEN ARCHITECTURE ATLAS ↗',
      'eye.getit': '06 / GET FULLPOS',
      'eye.getitMeta': 'PYPI · 30 WHEELS · APACHE-2.0',
      'get.title': 'Install <span class="accent">in seconds.</span>',
      'get.lead': 'Zero compilers or C libraries required. 30 prebuilt wheels for Linux, macOS, and Windows.',
      'get.pkgHead': 'PYTHON PACKAGE',
      'get.extraDesc': 'Optional extras: <code>pip install &quot;fullpos[io]&quot;</code> (netCDF4 + h5netcdf) and companion pure-Rust GRIB I/O <code>pip install &quot;gribx&gt;=0.5.0&quot;</code>.',
      'get.resHead': 'RESOURCES',
      'get.resDesc': 'Browse the interactive Architecture Atlas, 14 executed ERA5 &amp; ORAS5 notebook tutorials, changelog, and release wheels on GitHub &amp; PyPI.',
      'get.tutBtn': 'TUTORIALS GALLERY →',
      'get.atlasBtn': 'ARCHITECTURE ATLAS ↗',
      'get.repoBtn': 'GITHUB REPO ↗',
      'foot.copy': 'FULLPOS · APACHE-2.0 · OPENIFS CY49R1/CY50R1 + MIR',
      'foot.tut': 'TUTORIALS',
      'foot.atlas': 'ATLAS',
      'foot.val': 'VALIDATION',
      'foot.issues': 'ISSUES',
      'tutpage.eye': '01 / TUTORIALS &amp; GALLERY',
      'tutpage.eyeMeta': '14 EXECUTED NOTEBOOKS · ERA5 O320 · ORAS5 · V0.8.1',
      'tutpage.title': 'Applied <span class="accent">post-processing workflows.</span>',
      'tutpage.lead': 'Fourteen focused click-to-explore Jupyter tutorials covering FullPos core grids, spectral, vertical, ocean &amp; Zarr streaming workflows (v0.8.1) on real ERA5 137L and ORAS5 ocean fields.'
    },
    zh: {
      'nav.fullpos': 'FULLPOS',
      'nav.highlights': '核心特性',
      'nav.benchmarks': '性能基准',
      'nav.code': '代码示例',
      'nav.tutorials': '教程图库',
      'nav.domains': '领域架构',
      'nav.getit': '快速安装',
      'nav.atlas': '架构图谱',
      'eye.fullpos': '01 / FULLPOS',
      'eye.fullposMeta': '纯 RUST 内核 · OPENIFS CY49R1 / CY50R1 · V0.8.1',
      'hero.title': '大气模式后处理，<span class="accent">纯 Rust 原生加速</span>。',
      'hero.sub': '将完整的 ECMWF OpenIFS CY49R1/CY50R1 FULLPOS、ecTrans 球谐谱变换、17 个大气物理子模块与 MIR 水平/守恒重网格封装为单个 &le; 9.50 MiB Python 轮子（Linux x86_64 cp312 实测 7.20 MiB）。支持 T<sub>L</sub> 球谐谱空间、地形追随 η 垂直坐标、高斯网格与嵌套 HEALPix，最高提速 95.7× 并降低 94.8% 峰值内存，零 Fortran / C / FIAT / OpenBLAS / MPI 依赖。',
      'hero.ctaInstall': 'PIP INSTALL FULLPOS',
      'hero.ctaAtlas': '交互架构图谱 ↗',
      'hero.ctaGithub': '访问 GITHUB ↗',
      'hero.meta': 'APACHE-2.0 · 30 个预编译轮子 · PYTHON 3.10–3.15 · LINUX · MACOS · WINDOWS',
      'promo.label': '宣传演示片 · 八幕架构全景导览',
      'promo.meta': '1080P · 60 FPS · 00:30 · 含配乐',
      'promo.cap': '30 秒纵览 FullPos 核心能力：涵盖 OpenIFS CY49R1 垂直 APACHE/LESCALE、ecTrans 球谐谱变换、MIR 守恒重网格化、真实 1979-01 ERA5 137 层性能基准（最高 95.7× 加速、−94.8% 峰值内存）以及 O(1) 常数内存 Zarr v3 流式处理。',
      'eye.highlights': '02 / 核心特性',
      'eye.highlightsMeta': '零 FORTRAN 依赖 · 比特级精度对齐',
      'hl.title': '模式物理内核，<span class="accent">告别 C 胶水。</span>',
      'hl.lead': '五大纯 Rust Crate 协同替代传统 gfortran / ecTrans / FIAT 工具链，兼顾决定性精度与极低内存。',
      'hl.c1Title': '独立自包含二进制轮子',
      'hl.c1Desc': '全跨平台 30 个预编译轮子（Linux x86_64/aarch64、macOS arm64/x86_64、Windows）内仅含单个 &le; 9.50 MiB 扩展模块 fullpos._fullpos_rs（Linux x86_64 cp312 为 7.20 MiB、Windows x86_64 cp312 为 7.14 MiB），彻底零 Fortran/C/MPI 运行时依赖。',
      'hl.c2Title': '球谐谱 T<sub>L</sub> 与 HEALPix 变换',
      'hl.c2Desc': '基于 faer DGEMM 勒让德正交与 realfft 的全谱变换（支持显式高截断如 F480 上 T639）、Helmholtz 分解、Cesaro/动能谱、HEALPix 谱变换、LAM Boyd E 区及 Schmidt 拉伸变换。',
      'hl.c3Title': 'MIR 水平插值与守恒重网格',
      'hl.c3Desc': '内置 SUHOW/FPINT/WENO/LSM 海陆掩膜插值、一阶/二阶与 FCT/CAAS 正定守恒映射、SphereKdTree KNN/Voronoi、有限元、Nabla 有限体积算子、Arakawa-C、Cubed-Sphere 及 .fpw 内存映射权重缓存。',
      'hl.c4Title': 'APACHE / LESCALE 与垂直微积分',
      'hl.c4Desc': '严格对齐 OpenIFS CY49R1/CY50R1 湿气体 GPRCP 垂直插值（P/θ/H/PV）、927 地形重构 PORO1!=PORO2、CY50R1 VFE 与 LAQMLIMITER、PPM 守恒重映射、SL3D 三维轨迹、CAPE/CIN/SRH/MSLP、adiab 动力学、column_cumsum、7 网格质量流函数与连续方程垂直速度。',
      'hl.c5Title': '全链路参数可调与物理套件',
      'hl.c5Desc': '完整覆盖 17 个 CY49R1/CY50R1 大气物理子模块（边界层/RADVIS 海雾/CAMS 与 EQSAM4clim/对流闪电/重力波/ACRANEB 与 McICA/2024 CAT 与 MWT EDR），免重编即可调节 PlannerPolicy、RuntimeConfig 与全量校验过的 *Constants/*Config 参数束。',
      'hl.c6Title': 'O(1) 流式执行与 gribx 联动',
      'hl.c6Desc': '支持 Zarr v3 / Icechunk 块对齐流式重网格（~395 MiB 恒定峰值内存）、跨块 18 矩垂直流式累加器、协同进程池规划、PEP 561 .pyi + .fp xarray 访问器，并与纯 Rust GRIB 引擎 gribx>=0.5.0 无缝协同。',
      'eye.benchmarks': '03 / 性能基准',
      'eye.benchmarksMeta': '1979-01 ERA5 137 层 · 28 线程 · KERNEL VMHWM',
      'bench.title': '最高提速 95.7×。<span class="accent">内存直降 94.8%。</span>',
      'bench.lead': '基于真实 1979-01 ERA5 137 层模式数据（T639 / N320 542,080 格点 → F480 / 37 等压面）在 40 核 Linux 计算节点独立子进程实测。',
      'kpi.k1Label': '水平单调插值 F64',
      'kpi.k1Sub': 'N320→F480 137L (27.1s → 0.28s)',
      'kpi.k2Label': 'APACHE F64 垂直插值',
      'kpi.k2Sub': 'u,v,q 与 Fortran 0.0 比特一致',
      'kpi.k3Label': '峰值内存降幅',
      'kpi.k3Sub': '32.1 GiB → 1.68 GiB (原生 f32)',
      'kpi.k4Label': '基准校验通过',
      'kpi.k4Sub': '375 组比对 0 个 float64 异常点',
      'bench.viewBars': '可视化对比',
      'bench.viewTable': '完整数据表',
      'bench.precF64': 'FLOAT64',
      'bench.precF32': 'FLOAT32',
      'bench.studioFoot': '基于真实 1979-01 ERA5 137 层（542,080 格点）· 独立 Linux HPC 子进程实测 · 内核 VmHWM · 28 线程 · 加速比越高、内存越低越好。',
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
      'tab.streaming': '流式计算 &amp; 参数治理',
      'tab.gribx': 'gribx 读写联动',
      'btn.copy': '复制',
      'btn.copied': '已复制',
      'eye.domains': '05 / 领域架构与图谱',
      'eye.domainsMeta': '五大 RUST CRATE · OPENIFS + MIR + OCEAN',
      'dom.title': '五个 Crate，<span class="accent">凝聚单轮。</span>',
      'dom.lead': '模块化纯 Rust 架构全面覆盖 OpenIFS CY49R1/CY50R1、ECMWF MIR 2.0、17 个大气物理子模块、HEALPix 与海洋多垂直坐标。',
      'dom.crateHead': 'RUST 工作区与 PYTHON 接口层',
      'dom.guideHead': '专题文档与实测报告',
      'dom.tutKey': '教程图库',
      'dom.tutLink': 'docs/tutorials.html — 14 篇真实 ERA5 与 ORAS5 交互式教程 →',
      'dom.atlasEyebrow': '交互式架构全景图谱与教程中心',
      'dom.atlasTitle': '深入探索 FullPos 与 OpenIFS CY49R1/CY50R1 及 MIR 2.0 的每一枚核心算子',
      'dom.atlasDesc': '在交互式架构图谱中实时检视所有已实现算子、跨层依赖与 14 篇专题 Jupyter 教程。',
      'dom.tutBtn': '进入教程图库 →',
      'dom.atlasBtn': '打开交互架构图谱 ↗',
      'eye.getit': '06 / 快速安装',
      'eye.getitMeta': 'PYPI · 30 预编译轮子 · APACHE-2.0',
      'get.title': '数秒内 <span class="accent">安装就绪。</span>',
      'get.lead': '免编译、免配置 C/Fortran 环境，开箱即享 30 个全平台预编译轮子。',
      'get.pkgHead': 'PYTHON 安装包',
      'get.extraDesc': '可选扩展：<code>pip install &quot;fullpos[io]&quot;</code>（netCDF4 + h5netcdf）以及纯 Rust GRIB 伴侣库 <code>pip install &quot;gribx&gt;=0.5.0&quot;</code>。',
      'get.resHead': '相关资源',
      'get.resDesc': '前往交互架构图谱、14 篇 ERA5 与 ORAS5 教程、版本变更日志及 GitHub / PyPI 发布页查阅详情。',
      'get.tutBtn': '进入教程图库 →',
      'get.atlasBtn': '交互架构图谱 ↗',
      'get.repoBtn': 'GITHUB 仓库 ↗',
      'foot.copy': 'FULLPOS · APACHE-2.0 · OPENIFS CY49R1/CY50R1 + MIR',
      'foot.tut': '教程图库',
      'foot.atlas': '架构图谱',
      'foot.val': '验证报告',
      'foot.issues': '问题反馈',
      'tutpage.eye': '01 / 教程与绘图图库',
      'tutpage.eyeMeta': '14 篇实测 NOTEBOOK · ERA5 O320 · ORAS5 · V0.8.1',
      'tutpage.title': '实战 <span class="accent">大气与海洋后处理工作流。</span>',
      'tutpage.lead': '基于真实 ERA5 137 层与 ORAS5 海洋资料，覆盖 FullPos 核心网格、谱变换、垂直插值、海洋与 Zarr 流式工作流（v0.8.1）的 14 篇专题交互教程。'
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
        '# Configure dynamic memory planner & runtime caches without wheel recompilation',
        'policy = PlannerPolicy(headroom_fraction=0.75, low_ram_ceiling_bytes=16 * 1024**3)',
        '',
        'with runtime_config(plan_cache_capacity=64):',
        '    plan = plan_stream_regrid("era5_o320.zarr", target_grid="LL0.25", max_mem="auto", policy=policy)',
        '    ds_out = plan.execute()',
        '',
        '# O(1) bounded-memory cross-chunk 18-moment energy budget streaming',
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

  var BENCH_ROWS = [
    {
      nameEn: 'Horiz q Mono (N320→F480)',
      nameZh: '水平单调插值 q (N320→F480)',
      f64: { speedup: 95.7, timeStr: '0.28 s vs 27.1 s', parity: 'max_abs = 7.0e-16', rustGib: 2.6, baseGib: 6.8, savePct: '−62.0%' },
      f32: { speedup: 82.6, timeStr: '82.6× vs Fortran', parity: 'native f32', rustGib: 1.3, baseGib: 6.8, savePct: '−80.8%' }
    },
    {
      nameEn: 'Vert APACHE (137L→37P)',
      nameZh: '垂直 APACHE (137L→37P)',
      f64: { speedup: 68.0, timeStr: '0.73 s vs 49.5 s', parity: 'u,v,q: 0.0 bit-exact', rustGib: 3.0, baseGib: 30.1, savePct: '−89.9%' },
      f32: { speedup: 74.0, timeStr: '0.69 s vs 50.7 s', parity: 'rel <= 4.8e-8', rustGib: 1.68, baseGib: 32.1, savePct: '−94.8%' }
    },
    {
      nameEn: 'Vert Targets (P / θ / H / PV)',
      nameZh: '多垂直目标 (P / θ / H / PV)',
      f64: { speedup: 53.2, badgeNote: ' · PV 293×', timeStr: '1.61 s vs 85.5 s', parity: 'H,PV: 0.0 bit-exact', rustGib: 3.6, baseGib: 13.6, savePct: '−73.5%' },
      f32: { speedup: 58.1, timeStr: '58.1× vs Fortran', parity: 'native f32', rustGib: 2.1, baseGib: 13.6, savePct: '−84.6%' }
    },
    {
      nameEn: 'Spectral Wind (T639→F480 u,v)',
      nameZh: '球谐风场 (T639→F480 u,v)',
      f64: { speedup: 17.7, timeStr: '1.01 s vs 17.8 s', parity: 'rel <= 5.5e-12', rustGib: 5.8, baseGib: 13.8, savePct: '−57.9%' },
      f32: { speedup: 20.7, timeStr: '20.7× vs Fortran', parity: 'native f32', rustGib: 3.4, baseGib: 13.8, savePct: '−75.5%' }
    }
  ];

  function getSavedLang() {
    try {
      var saved = localStorage.getItem('fullpos-lang');
      return saved === 'zh' ? 'zh' : 'en';
    } catch (e) {
      return 'en';
    }
  }

  var state = {
    lang: getSavedLang(),
    theme: document.documentElement.getAttribute('data-theme') || 'light',
    tab: 'spectral',
    benchView: 'bars',
    benchPrec: 'f64',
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
      heroBanner.src = (isDark ? 'assets/fullpos-banner-dark.svg' : 'assets/fullpos-banner.svg') + '?v=0.8.1';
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
    try {
      localStorage.setItem('fullpos-lang', state.lang);
    } catch (e) {}

    var nodes = document.querySelectorAll('[data-i18n]');
    var dict = I18N[state.lang];
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute('data-i18n');
      if (dict[key] !== undefined) {
        nodes[i].innerHTML = dict[key];
      }
    }

    var biNodes = document.querySelectorAll('[data-en][data-zh]');
    for (var j = 0; j < biNodes.length; j++) {
      var el = biNodes[j];
      var text = state.lang === 'zh' ? el.getAttribute('data-zh') : el.getAttribute('data-en');
      if (el.children.length === 1 && el.children[0].tagName === 'A') {
        el.children[0].textContent = text;
      } else {
        el.textContent = text;
      }
    }

    var enBtn = document.getElementById('lang-en');
    var zhBtn = document.getElementById('lang-zh');
    if (enBtn && zhBtn) {
      enBtn.classList.toggle('is-active', state.lang === 'en');
      zhBtn.classList.toggle('is-active', state.lang === 'zh');
    }

    renderCodeTab(state.tab);
    renderBenchStudio();
    updateRulerLabelsLanguage();
    updateSectionMarks();
    updateRuler();
  }

  function renderBenchStudio() {
    var barsPanel = document.getElementById('bench-panel-bars');
    var tablePanel = document.getElementById('bench-panel-table');
    var precGroup = document.getElementById('bench-prec-group');
    var legendEl = document.getElementById('bench-legend');
    if (!barsPanel || !tablePanel) {
      return;
    }

    var isBars = state.benchView === 'bars';
    barsPanel.hidden = !isBars;
    tablePanel.hidden = isBars;
    if (precGroup) {
      precGroup.style.display = isBars ? '' : 'none';
    }
    if (legendEl) {
      legendEl.style.display = isBars ? '' : 'none';
    }

    var viewBtns = document.querySelectorAll('.bench-tab[data-bench-view]');
    for (var v = 0; v < viewBtns.length; v++) {
      var vActive = viewBtns[v].getAttribute('data-bench-view') === state.benchView;
      viewBtns[v].classList.toggle('is-active', vActive);
      viewBtns[v].setAttribute('aria-selected', vActive ? 'true' : 'false');
    }

    var precBtns = document.querySelectorAll('.bench-prec-btn[data-bench-prec]');
    for (var p = 0; p < precBtns.length; p++) {
      var pActive = precBtns[p].getAttribute('data-bench-prec') === state.benchPrec;
      precBtns[p].classList.toggle('is-active', pActive);
    }

    if (!isBars) {
      return;
    }

    var isZh = state.lang === 'zh';
    var prec = state.benchPrec === 'f32' ? 'f32' : 'f64';
    var maxSpeed = 100;
    var maxMem = 32.5;

    var leftTitle = isZh ? '运行加速比（相对 Fortran）' : 'Wall-Clock Speedup (vs Fortran)';
    var leftUnit = prec.toUpperCase() + ' · HIGHER IS BETTER';
    var rightTitle = isZh ? '峰值内存 VmHWM (GiB)' : 'Peak Memory VmHWM (GiB)';
    var rightUnit = prec.toUpperCase() + ' · LOWER IS BETTER';

    var leftRowsHtml = '';
    var rightRowsHtml = '';

    for (var i = 0; i < BENCH_ROWS.length; i++) {
      var row = BENCH_ROWS[i];
      var d = row[prec];
      var title = isZh ? row.nameZh : row.nameEn;
      var speedPct = Math.max(4, Math.min(100, (d.speedup / maxSpeed) * 100));
      var speedBadge = d.speedup.toFixed(1) + '×' + (d.badgeNote || '');

      leftRowsHtml +=
        '<div class="bench-row">' +
          '<div class="bench-row__top">' +
            '<span class="bench-row__name">' + escapeHtml(title) + '</span>' +
            '<span class="bench-row__gain">' + escapeHtml(speedBadge) + '</span>' +
          '</div>' +
          '<div class="bench-track-group">' +
            '<div class="bench-bar-line">' +
              '<div class="bench-track"><div class="bench-fill bench-fill--rust" style="width:' + speedPct.toFixed(1) + '%"></div></div>' +
              '<span class="bench-val bench-val--rust">' + escapeHtml(d.timeStr) + '</span>' +
            '</div>' +
          '</div>' +
          '<div class="bench-row__meta">' + escapeHtml(d.parity) + '</div>' +
        '</div>';

      var rustMemPct = Math.max(3, Math.min(100, (d.rustGib / maxMem) * 100));
      var baseMemPct = Math.max(3, Math.min(100, (d.baseGib / maxMem) * 100));
      var rustGibStr = d.rustGib === 1.68 ? '1.68' : d.rustGib.toFixed(1);
      var baseGibStr = d.baseGib.toFixed(1);

      rightRowsHtml +=
        '<div class="bench-row">' +
          '<div class="bench-row__top">' +
            '<span class="bench-row__name">' + escapeHtml(title) + '</span>' +
            '<span class="bench-row__gain">' + escapeHtml(d.savePct) + ' RSS</span>' +
          '</div>' +
          '<div class="bench-track-group">' +
            '<div class="bench-bar-line">' +
              '<div class="bench-track"><div class="bench-fill bench-fill--rust" style="width:' + rustMemPct.toFixed(1) + '%"></div></div>' +
              '<span class="bench-val bench-val--rust">' + rustGibStr + ' GiB</span>' +
            '</div>' +
            '<div class="bench-bar-line">' +
              '<div class="bench-track"><div class="bench-fill bench-fill--base" style="width:' + baseMemPct.toFixed(1) + '%"></div></div>' +
              '<span class="bench-val">' + baseGibStr + ' GiB</span>' +
            '</div>' +
          '</div>' +
        '</div>';
    }

    barsPanel.innerHTML =
      '<div class="bench-col">' +
        '<div class="bench-col__head">' +
          '<h3 class="bench-col__title">' + escapeHtml(leftTitle) + '</h3>' +
          '<span class="bench-col__unit hud-label">' + escapeHtml(leftUnit) + '</span>' +
        '</div>' +
        leftRowsHtml +
      '</div>' +
      '<div class="bench-col">' +
        '<div class="bench-col__head">' +
          '<h3 class="bench-col__title">' + escapeHtml(rightTitle) + '</h3>' +
          '<span class="bench-col__unit hud-label">' + escapeHtml(rightUnit) + '</span>' +
        '</div>' +
        rightRowsHtml +
      '</div>';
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
    dragLerpRaf: 0,
    dragTargetScrollY: 0,
    dragCurrentScrollY: 0,
    dragPointerY: null,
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
    var isDesktop = desktopMQ ? desktopMQ.matches : window.innerWidth >= 1024;
    document.documentElement.setAttribute('data-ruler', isDesktop ? 'on' : 'off');
    if (!isDesktop) {
      updateActiveSection();
      return;
    }

    var track = document.getElementById('ruler-track');
    var needle = document.getElementById('ruler-needle');
    var scrubBar = document.getElementById('ruler-scrub-bar');
    var tape = document.getElementById('ruler-tape');
    var band = document.getElementById('ruler-viewport-band');
    var rulerEl = document.getElementById('scroll-ruler');
    if (!track || !needle || !tape || !band || !rulerEl) {
      updateActiveSection();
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
    var bandH = Math.max(32, Math.min(usable * 0.42, viewFrac * usable));
    var bandTop = Math.max(0, Math.min(trackH - bandH, y - bandH * p));
    band.style.top = bandTop.toFixed(1) + 'px';
    band.style.height = bandH.toFixed(1) + 'px';

    if (scrubBar) {
      var barY = rulerState.isScrubbing && rulerState.dragPointerY !== null
        ? rulerState.dragPointerY
        : Math.min(trackH - 2, bandTop + bandH);
      scrubBar.style.top = Math.max(2, Math.min(trackH - 2, barY)).toFixed(1) + 'px';
    }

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
    rulerState.dragTargetScrollY = window.scrollY;
    rulerState.dragCurrentScrollY = window.scrollY;
    rulerState.dragPointerY = null;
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
    rulerState.dragPointerY = null;
    if (rulerState.dragLerpRaf) {
      window.cancelAnimationFrame(rulerState.dragLerpRaf);
      rulerState.dragLerpRaf = 0;
    }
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

  function stepDragLerp() {
    rulerState.dragLerpRaf = 0;
    if (!rulerState.isScrubbing) {
      return;
    }
    var target = rulerState.dragTargetScrollY;
    var diff = target - rulerState.dragCurrentScrollY;
    if (Math.abs(diff) < 0.75) {
      rulerState.dragCurrentScrollY = target;
    } else {
      rulerState.dragCurrentScrollY += diff * 0.24;
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    window.scrollTo({
      top: rulerState.dragCurrentScrollY,
      behavior: 'auto'
    });
    updateRuler();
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
    rulerState.dragPointerY = clientY - rect.top;
    rulerState.dragTargetScrollY = rel * getMaxScroll();
    if (!rulerState.dragLerpRaf) {
      rulerState.dragLerpRaf = window.requestAnimationFrame(stepDragLerp);
    }
    updateRuler();
  }

  function bindRulerEvents() {
    var rulerEl = document.getElementById('scroll-ruler');
    if (!rulerEl) {
      return;
    }

    rulerEl.addEventListener('pointerenter', function () {
      document.documentElement.setAttribute('data-ruler-hover', 'on');
    });
    rulerEl.addEventListener('pointerleave', function () {
      if (!rulerState.isScrubbing) {
        document.documentElement.removeAttribute('data-ruler-hover');
      }
    });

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

  function revealVisibleElements() {
    var vh = window.innerHeight || 900;
    var items = document.querySelectorAll('[data-reveal]:not(.is-revealed)');
    for (var i = 0; i < items.length; i++) {
      var rect = items[i].getBoundingClientRect();
      if (rect.top < vh * 0.96) {
        items[i].classList.add('is-revealed');
      }
    }
    var lines = document.querySelectorAll('.section-band[data-reveal-line]:not(.is-line-revealed)');
    for (var l = 0; l < lines.length; l++) {
      var lRect = lines[l].getBoundingClientRect();
      if (lRect.top < vh * 0.96) {
        lines[l].classList.add('is-line-revealed');
      }
    }
  }

  function initReveal() {
    var cells = document.querySelectorAll('.hairline-grid [data-reveal], .split-grid [data-reveal]');
    for (var c = 0; c < cells.length; c++) {
      cells[c].style.setProperty('--reveal-delay', ((c % 3) * 70) + 'ms');
    }

    var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced || !('IntersectionObserver' in window)) {
      var all = document.querySelectorAll('[data-reveal]');
      for (var i = 0; i < all.length; i++) {
        all[i].classList.add('is-revealed');
      }
      var allLines = document.querySelectorAll('.section-band[data-reveal-line]');
      for (var l = 0; l < allLines.length; l++) {
        allLines[l].classList.add('is-line-revealed');
      }
      return;
    }

    var io = new IntersectionObserver(function (entries) {
      for (var i = 0; i < entries.length; i++) {
        if (entries[i].isIntersecting) {
          var t = entries[i].target;
          if (t.hasAttribute('data-reveal')) {
            t.classList.add('is-revealed');
          }
          if (t.hasAttribute('data-reveal-line')) {
            t.classList.add('is-line-revealed');
          }
          io.unobserve(t);
        }
      }
    }, { threshold: 0.06, rootMargin: '0px 0px -32px 0px' });

    var items = document.querySelectorAll('[data-reveal], .section-band[data-reveal-line]');
    for (var j = 0; j < items.length; j++) {
      io.observe(items[j]);
    }
    revealVisibleElements();
  }

  function ensureRulerFrost() {
    if (!document.querySelector('.ruler-frost')) {
      var labels = document.getElementById('ruler-labels');
      if (labels && labels.parentNode) {
        var frost = document.createElement('div');
        frost.className = 'ruler-frost';
        frost.setAttribute('aria-hidden', 'true');
        labels.parentNode.insertBefore(frost, labels);
      }
    }
  }

  function init() {
    collectSections();
    ensureRulerFrost();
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

    var benchTabs = document.querySelectorAll('.bench-tab[data-bench-view]');
    for (var bt = 0; bt < benchTabs.length; bt++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          state.benchView = btn.getAttribute('data-bench-view') || 'bars';
          renderBenchStudio();
          updateSectionMarks();
          updateRuler();
        });
      })(benchTabs[bt]);
    }

    var precBtns = document.querySelectorAll('.bench-prec-btn[data-bench-prec]');
    for (var bp = 0; bp < precBtns.length; bp++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          state.benchPrec = btn.getAttribute('data-bench-prec') || 'f64';
          renderBenchStudio();
        });
      })(precBtns[bp]);
    }

    var codeTabs = document.querySelectorAll('.code-tab');
    for (var i = 0; i < codeTabs.length; i++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          renderCodeTab(btn.getAttribute('data-tab'));
          updateSectionMarks();
          updateRuler();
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

    var nbCodes = document.querySelectorAll('.nb-code');
    for (var nc = 0; nc < nbCodes.length; nc++) {
      nbCodes[nc].innerHTML = highlightPython(nbCodes[nc].textContent || '');
    }

    var nbCopyBtns = document.querySelectorAll('.nb-copy-btn');
    for (var nb = 0; nb < nbCopyBtns.length; nb++) {
      (function (btn) {
        btn.addEventListener('click', function () {
          var cell = btn.closest('.nb-cell');
          var codeEl = cell ? cell.querySelector('.nb-code') : null;
          copyWithFeedback(btn, codeEl ? codeEl.textContent : '');
        });
      })(nbCopyBtns[nb]);
    }

    var tutPills = document.querySelectorAll('.tut-pill[data-tut-cat]');
    if (tutPills.length > 0) {
      for (var tp = 0; tp < tutPills.length; tp++) {
        (function (pill) {
          pill.addEventListener('click', function () {
            var cat = pill.getAttribute('data-tut-cat') || 'all';
            for (var k = 0; k < tutPills.length; k++) {
              var active = tutPills[k].getAttribute('data-tut-cat') === cat;
              tutPills[k].classList.toggle('is-active', active);
              tutPills[k].setAttribute('aria-pressed', active ? 'true' : 'false');
            }
            var cards = document.querySelectorAll('.tut-cell[data-tut-cat]');
            for (var c = 0; c < cards.length; c++) {
              var match = cat === 'all' || cards[c].getAttribute('data-tut-cat') === cat;
              cards[c].classList.toggle('is-hidden', !match);
              if (match) {
                cards[c].classList.add('is-revealed');
              }
            }
            updateSectionMarks();
            updateRuler();
          });
        })(tutPills[tp]);
      }
    }

    bindRulerEvents();
    updateSectionMarks();
    updateRuler();
    initReveal();

    var rafPending = false;
    function scheduleUpdate() {
      if (rafPending) {
        return;
      }
      rafPending = true;
      window.requestAnimationFrame(function () {
        rafPending = false;
        revealVisibleElements();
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
    window.addEventListener('load', function () {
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
