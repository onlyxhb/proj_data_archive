"""
============================================================
  resources-xhb → resources 一键加密工具
============================================================

目标资源目录（修改这里即可切换目标）
"""
TARGET_DIR = r"E:\ShuZhidaoyan\app\resources"

"""
源目录（明文目录，脚本所在目录）
"""
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
XHB_DIR = SCRIPT_DIR

import sys
from pathlib import Path

# 添加 backend 到路径，以便导入 license_guard
# SCRIPT_DIR = .../resources-xhb，parent = .../app，backend 在 .../app/backend
sys.path.insert(0, str(Path(SCRIPT_DIR).parent / "backend"))

from license_guard import _RESOURCE_KEY, _RESOURCE_MAGIC
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

RESOURCES_DIR = Path(TARGET_DIR)


def encrypt_file(plaintext_path: Path, enc_output: Path) -> bool:
    """加密单个文件为 .enc 格式。"""
    try:
        plaintext = plaintext_path.read_bytes()
        nonce = os.urandom(12)
        aesgcm = AESGCM(_RESOURCE_KEY)
        ciphertext_with_tag = aesgcm.encrypt(nonce, plaintext, None)
        enc_output.parent.mkdir(parents=True, exist_ok=True)
        enc_output.write_bytes(_RESOURCE_MAGIC + nonce + ciphertext_with_tag)
        return True
    except Exception as e:
        print(f"  ❌ {plaintext_path.relative_to(XHB_DIR)}: {e}")
        return False


def encrypt_all():
    """加密 XHB_DIR 中子目录下的 .json/.md/.txt 文件。"""
    target_extensions = {'.json', '.md', '.txt'}

    enc_files = [
        f for f in Path(XHB_DIR).rglob("*")
        if f.is_file() and f.parent != Path(XHB_DIR) and f.suffix.lower() in target_extensions
    ]

    if not enc_files:
        print("  没有发现需要加密的文件。")
        return 0

    print(f"\n🔒 加密 {len(enc_files)} 个文件...")
    success = 0
    for src in enc_files:
        rel = src.relative_to(XHB_DIR)
        dst = RESOURCES_DIR / rel.with_suffix(rel.suffix + '.enc')

        if encrypt_file(src, dst):
            src.unlink()
            success += 1

    return success


def clean_enc_in_xhb():
    """清理 XHB_DIR 中残留的 .enc 文件。"""
    enc_files = [f for f in Path(XHB_DIR).rglob("*.enc")]
    if enc_files:
        print(f"\n🧹 清理 {len(enc_files)} 个残留 .enc 文件...")
        for f in enc_files:
            f.unlink()
    return len(enc_files)


def main():
    print("=" * 60)
    print(f"  源目录: {XHB_DIR}")
    print(f"  目标目录: {RESOURCES_DIR}")
    print("=" * 60)

    enc_ok = encrypt_all()
    clean_ok = clean_enc_in_xhb()

    print("\n" + "=" * 60)
    if enc_ok == 0:
        print("没有需要加密的文件。")
    else:
        print(f"✅ 完成！加密: {enc_ok} 个文件，清理残留 .enc: {clean_ok}")
        print(f"   输出目录: {RESOURCES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
