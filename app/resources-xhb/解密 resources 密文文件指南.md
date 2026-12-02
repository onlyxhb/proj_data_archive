# resources 密文解密与加密指南

## 加密原理

`E:\ShuZhidaoyan\app\resources` 子目录中的 JSON / MD / TXT 文件在发布包中被加密为 `.enc`，格式如下：

```
SZR1 (4 字节魔数) + nonce (12 字节随机) + AES-256-GCM 密文 + 16 字节认证标签
```

解密依赖 `app\backend\license_guard.cp313-win_amd64.pyd` 编译产物中的 `read_resource()` 函数和 AES-GCM 密钥。

## 文件清单

### 需要解密的文件（子目录中的 .enc）

| 目录 | 类型 | 数量 |
|------|------|------|
| `prompts/` | 提示词规则、技能说明 | ~10 个 |
| `workflows/` | ComfyUI 工作流 | ~8 个 |
| `templates/` | 同风格模板 | 1 个大文件 |
| `templates/same_style_samples/` | 样本 JSON | ~98 个 |
| `infinite_canvas/` | 模型目录 | 1 个 |

### 需要直接复制的文件（非 .enc）

| 类型 | 说明 |
|------|------|
| `templates/same_style_samples/*.jpg` | 参考图 |
| `templates/same_style_samples/*.mp4` | 参考视频 |
| `licenses/*.txt` / `*.md` | 开源许可文件 |
| `app_icon.ico` | 程序图标 |
| `license_ca.pem` / `license_public.pem` | 证书 |

## 一键操作

`E:\ShuZhidaoyan\app\resources-xhb\` 目录下提供了完整工具集：

### 🔓 解密（密文 → 明文）

**双击运行：`解密.bat`**

或命令行：
```bash
cd E:\ShuZhidaoyan
python app/resources-xhb/decrypt_resources.py
```

**步骤：**
1. 解密所有 `.enc` 加密文件
2. 复制所有非 `.enc` 文件（.jpg/.mp4/.ico/.pem/.txt 等）
3. 输出到 `resources-xhb`，验证完整性

### 🔒 加密（明文 → 密文）

**双击运行：`加密.bat`**

或命令行：
```bash
cd E:\ShuZhidaoyan
python app/resources-xhb/encrypt_resources.py
```

**步骤：**
1. 读取 `resources-xhb` 中子目录下的 `.json/.md/.txt` 文件
2. 使用 AES-256-GCM 加密为 `.enc`，写回 `resources`
3. 删除 `resources-xhb` 中对应的明文文件
4. 清理 `resources-xhb` 中残留的旧 `.enc` 文件

**注意：** 加密只处理 `.json/.md/.txt` 扩展名的文件，不加密 `.jpg/.mp4/.ico/.pem` 等二进制文件。

## 输出目录结构

解密后 `resources-xhb` 的完整结构：

```
app/resources-xhb/
├── app_icon.ico
├── license_ca.pem
├── license_public.pem
├── decrypt_resources.py      # 解密脚本
├── encrypt_resources.py      # 加密脚本
├── 解密.bat                  # 一键解密
├── 加密.bat                  # 一键加密
├── 解密 resources 密文文件指南.md
├── licenses/                 # 许可文件（明文）
│   ├── AISHELL-3-Apache-2.0-LICENSE.txt
│   ├── ...
├── infinite_canvas/
│   ├── models.json           # 解密后明文
├── prompts/
│   ├── h3_ref2va_rules.txt   # 解密后明文
│   ├── ...
├── templates/
│   ├── same_style.json       # 解密后明文
│   └── same_style_samples/
│       ├── mmh3_004.jpg      # 原始文件
│       ├── mmh3_004.mp4      # 原始文件
│       ├── mmh3_004.json     # 解密后明文
│       └── ...
└── workflows/
    ├── h3_basic_t2v.json     # 解密后明文
    └── ...
```

## 脚本文件说明

| 文件 | 说明 |
|------|------|
| `decrypt_resources.py` | Python 解密脚本，解密 .enc + 复制明文 |
| `encrypt_resources.py` | Python 加密脚本，加密 .json/.md/.txt 回 .enc |
| `解密.bat` | Windows 双击一键解密 |
| `加密.bat` | Windows 双击一键加密 |

## 常见问题

**Q: 提示 `FileNotFoundError: *.enc.enc` 怎么办？**

A: `read_resource()` 接受不带 `.enc` 的明文路径，函数会自动追加。脚本已处理此问题。

**Q: 提示 `缺少加密资源文件` 怎么办？**

A: 检查原始 `.enc` 文件是否存在，以及 `app/backend/license_guard.cp313-win_amd64.pyd` 是否完整。

**Q: 加密后 resources 中原来的 .enc 文件还在吗？**

A: 加密脚本只写入新的 `.enc` 文件，不删除原始文件。原始 `release_id.json.enc`（根目录）不受影响。

**Q: 解密后 resources-xhb 中会有 .enc 文件吗？**

A: 解密脚本只产出明文文件，不含任何 `.enc` 文件。
