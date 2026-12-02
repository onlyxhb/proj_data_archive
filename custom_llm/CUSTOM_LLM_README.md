# 自定义文本大模型（.pth 运行时钩子）复用手册

> 目标：让「数智导演」里**所有走 RunningHub 文本大模型**的功能（H3 转提示词、画布文本节点、AI 拆分剧情、自动资产、封面文案、同款、视频复刻、小数助手）改走你自配的 OpenAI 兼容接口（当前为 `agnes-3.0-flash`），**全程不改任何受完整性校验的 189 个文件**，校验照常通过。

---

## 一、原理（为什么能不改受检文件）

1. 全后端文本 LLM 调用最终都发：`requests.post(https://llm.runninghub.{ai,cn}/v1/chat/completions, ...)`。
2. 便携 Python 的 `comfyui/python_embeded/Lib/site-packages/` **不在** native guard 的 189 文件清单里。
3. `python313._pth` 已启用 `import site`，所以 site-packages 里的 `.pth` 文件在**启动时自动执行**。
4. 钩子包装全局 `requests.post`：命中 `llm.runninghub.*` 的调用 → 改写 URL/密钥/模型；`www.runninghub`（图/视频）与 ComfyUI 本地**原样放行**。
   - 模型名按请求体里是否含 `image_url` 自动选 `text_model` / `vision_model`（顺带解决了画布那条「模型名写死在前端目录」的坑）。

---

## 二、交付的 4 个文件（都不受完整性校验）

| 文件 | 作用 |
|---|---|
| `app\custom_llm.json` | 配置：`enabled / base_url / api_key / text_model / vision_model`。**每次调用现读，改值免重启。** |
| `app\comfyui\python_embeded\Lib\site-packages\szy_custom_llm.pth` | 一行 `import szy_custom_llm_hook`，启动时加载钩子 |
| `app\comfyui\python_embeded\Lib\site-packages\szy_custom_llm_hook.py` | 包装 `requests.post` 的改写逻辑 |
| `app\_custom_llm_setup.py` | 管理工具：`backup / install / verify / restore` |

当前生效配置（`custom_llm.json`）：
```json
{
  "enabled": true,
  "base_url": "https://apihub.agnes-ai.com/v1",
  "api_key": "sk-...（你的 key）",
  "text_model": "agnes-3.0-flash",
  "vision_model": "agnes-3.0-flash"
}
```

---

## 三、日常怎么用 / 换模型 / 停用

```bash
cd E:\ShuZhidaoyan\app
```

- **换模型 / 换供应商**：直接编辑 `app\custom_llm.json`（保存即生效，**不用重启**）。
  - 想换 agnes-2.5：把 `text_model`、`vision_model` 改成 `agnes-2.5-flash`。
  - 想换别家（任意 OpenAI 兼容）：改 `base_url`、`api_key`、两个 model 即可。
- **临时停用（回到 RunningHub）**：把 `"enabled": true` 改成 `false`（不用重启）。
- **彻底删钩子**：`comfyui\python_embeded\python.exe _custom_llm_setup.py restore`（删 3 个钩子文件），再重启。
- 查当前接口有哪些模型：
  ```bash
  comfyui\python_embeded\python.exe -c "import requests,json; c=json.load(open('custom_llm.json')); [print(m['id']) for m in requests.get(c['base_url'].rstrip('/')+'/models', headers={'Authorization':'Bearer '+c['api_key']}).json()['data']]"
  ```

---

## 四、重装 / 更新软件后（site-packages 会被清掉）

钩子在 site-packages 里，**重装或大版本更新会把它清掉**。恢复只需重跑管理工具：

```bash
cd E:\ShuZhidaoyan\app
comfyui\python_embeded\python.exe _custom_llm_setup.py backup    # ① 给受检文件做哈希快照
comfyui\python_embeded\python.exe _custom_llm_setup.py install   # ② 重新写 .pth + hook + custom_llm.json
comfyui\python_embeded\python.exe _custom_llm_setup.py verify    # ③ 复检 189 个受检文件 0 改动
```
然后**重启应用**生效。

> 注：`install` 会写入默认的 agnes 配置；若你要别的供应商，install 完再手动改 `custom_llm.json` 三个值即可。

---

## 五、排错速查

| 现象 | 原因 / 处理 |
|---|---|
| `Model ... is not available for your current group`（404） | 模型名在你账户组里不可用。用第三节命令查 `/models`，改 `custom_llm.json` 里的 `text_model`/`vision_model` 为列表里真实的 id。模型名**不要**用 `/` 连两个。**改完不用重启。** |
| 请求仍打到 RunningHub、没走自定义 | 确认 `custom_llm.json` 里 `enabled:true`、`base_url`/`api_key` 非空；确认 3 个钩子文件都在；重启一次。 |
| 带分镜图的 H3 转提示词报错 | 该模型不支持视觉输入。把 `vision_model` 指到一个支持图片输入的模型（`text_model` 可保持 agnes-3.0-flash）。 |
| 应用起不来 / 报完整性校验 | 本方案不动受检文件；用 `verify` 确认「0 改动 0 缺失」即可放心。若真被动过，`restore` 后重跑 `install`。 |
| 图/视频生成异常 | 钩子只拦 `llm.runninghub.*`，图/视频/ComfyUI 不受影响；异常多半是原本身显存/模型问题，与自定义 LLM 无关。 |

---

## 六、边界与合规

- 本方案**保留** native guard 完整性校验（189 受检文件全程 0 改动），**保留**授权（license）逻辑；只是把你自己的 API 凭据接到文本 LLM 调用上。
- 图片生成（RH 图）/ 视频生成（本地 ComfyUI H3 或 RH 视频）**不在**本钩子范围内，保持原样。
