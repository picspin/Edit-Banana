# Edit-Banana Diff Trigger Checklist

本清单定义了代码仓库在各模块发生变更（Diff）时必须触发执行的自动化测试与端到端验证矩阵。

## 1. 变动路径与触发测试矩阵

| 变动文件/路径模式 | 影响范围 | 必须触发的验证套件 | 执行命令 |
|---|---|---|---|
| `server_pa.py` (API、渲染与导出核心) | 服务端路由、PIL 栅格渲染器、DrawIO XML 构造、区域解构 | 1. LaTeX 像素级导出测试<br>2. 核心编辑/导出属性测试<br>3. 新旧导出差分测试<br>4. 8000 端口健康检查 | `python -m unittest tests/test_latex_pixel_export.py`<br>`python -m unittest tests/test_property_editing_export.py`<br>`python -m unittest tests/test_differential_export.py` |
| `static/app.js` (前端画板、KaTeX 抓取、交互) | SVG foreignObject 流、DOM 节点事件、双向绑定、样式与图层 | 1. 语法检查 (`node -c static/app.js`)<br>2. 真实浏览器端到端冒烟测试 (Tern/Playwright) | `node -c static/app.js`<br>`python scripts/shadow_walkthrough.py` |
| `static/index.html` / `static/style.css` | 页面布局、UI 工具栏、图标徽标与下拉菜单 | 静态资源可达性与缓存失效验证 | `curl -f -s http://127.0.0.1:8000/ > /dev/null` |
| `modules/detection_contours.py` / `modules/fastsam_detection.py` | 轮廓提取、FastSAM 实例匹配、箭头 Hough 线段与去重 | FastSAM 检测与去重回归测试 | `python -m unittest tests/test_fastsam_detection.py` |
| `modules/data_types.py` / `modules/xml_merger.py` | 基础几何图元、数据结构定义与 DrawIO XML 合并 | 基础数据与合并测试套件 | `python -m unittest tests/test_xml_merger.py` (若存在) |
| 全局 / 提交前 (Pre-Commit) | 所有暂存区改动 | Pre-commit Hook 端到端自动化冒烟 | `bash scripts/precommit_smoke.sh` |

---

## 2. 核心属性与质量不变量 (Invariants)

1. **XML 格式良构性 (Well-formedness)**：无论标签文本或 LaTeX 公式中包含何种特殊字符（`<`, `>`, `&`, `"`, `'`, 换行符），导出的 DrawIO XML 必须可通过 `xml.etree.ElementTree` 解析，严禁出现语法截断或注入破坏。
2. **几何抗脆弱性 (Geometry Resilience)**：任何负数、零、超大尺寸或越界坐标，PIL 导出渲染器必须自动归一化处理（`max(1, width)`），严禁抛出未捕获异常或 500。
3. **颜色容错 (Safe Color Parsing)**：SVG `none` / `transparent` 及未定义颜色自动滤除，严禁向 PIL `getcolor()` 传递非法色值。
4. **LaTeX 像素一致性 (KaTeX Pixel-Level Export)**：公式图元必须经由浏览器端 HTML5 Canvas / SVG foreignObject 抓取为真实栅格切片并合成导出，严禁退化为纯 ASCII 反斜杠文本。
