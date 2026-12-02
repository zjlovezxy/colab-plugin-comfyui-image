# ComfyUI Image Studio (`colab-playground` Plugin)

纯净的 [colab-playground](https://github.com/scarletkc/colab-playground) 生图插件，在 Colab GPU 上一键启动 ComfyUI（含 `ComfyUI-GGUF` 与 `ComfyUI-Manager`），专注生图模型（如 Qwen-Image、FLUX、SDXL）。

## 安装方式

在 `colab-playground` 的 **Plugins（插件）** 页面点击 **Install a plugin**，粘贴本仓库地址：

```text
https://github.com/zjlovezxy/colab-plugin-comfyui-image
```

## 功能说明

- **纯净安装**：只安装 ComfyUI、可选的 `ComfyUI-GGUF` 和 `ComfyUI-Manager`，不下载多余的视频或超分权重。
- **自动下载模型**：填写 Hugging Face 仓库与精确文件名即可自动下载：
  - `.gguf` 文件 → `/content/ComfyUI/models/unet`
  - 其他格式（如 `.safetensors`）→ `/content/ComfyUI/models/diffusion_models`
  - 可选填写配套 Text Encoder（`models/text_encoders`）和 VAE（`models/vae`）。
- **Google Drive 持久化**：在运行表单中勾选挂载 Google Drive 后，会自动将模型目录与输出目录软链到 `MyDrive/ComfyUI-Image/`。
- **端口与心跳**：默认监听 `127.0.0.1:8188`，仅在安装、下载和 ComfyUI 队列有任务时刷新心跳，空闲时允许看门狗自动停机省费。
