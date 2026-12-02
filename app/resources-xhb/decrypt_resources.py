"""
============================================================
  resources → resources-xhb 一键解密工具
============================================================

目标资源目录（修改这里即可切换目标）
"""
TARGET_DIR = r"E:\ShuZhidaoyan\app\resources"

"""
输出目录（脚本所在目录，自动识别）
"""
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = SCRIPT_DIR

import sys
from pathlib import Path

# 添加 backend 到路径，以便导入 license_guard
# SCRIPT_DIR = .../resources-xhb，parent = .../app，backend 在 .../app/backend
sys.path.insert(0, str(Path(SCRIPT_DIR).parent / "backend"))

from license_guard import read_resource

RESOURCES_DIR = Path(TARGET_DIR)


def decrypt_enc_files():
    """解密所有 .enc 文件（子目录中的）。"""
    enc_files = [
        f for f in RESOURCES_DIR.rglob("*.enc")
        if f.parent != RESOURCES_DIR
    ]
    if not enc_files:
        print("  没有发现 .enc 加密文件。")
        return 0

    print(f"\n🔓 解密 {len(enc_files)} 个 .enc 文件...")
    success = 0
    for enc_path in enc_files:
        try:
            plaintext_input = str(enc_path.with_suffix(''))
            raw_data = read_resource(plaintext_input)
            plaintext_path = enc_path.with_name(enc_path.stem)
            relative_path = plaintext_path.relative_to(RESOURCES_DIR)
            out_path = Path(OUTPUT_DIR) / relative_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw_data)
            success += 1
        except Exception as e:
            print(f"  ❌ {relative_path}: {e}")
    return success


def copy_plain_files():
    """复制所有非 .enc 文件到输出目录。"""
    plain_files = [
        f for f in RESOURCES_DIR.rglob("*")
        if f.is_file() and not f.name.endswith('.enc')
    ]
    if not plain_files:
        print("  没有发现明文文件。")
        return 0

    print(f"\n📋 复制 {len(plain_files)} 个明文文件...")
    success = 0
    for src in plain_files:
        rel = src.relative_to(RESOURCES_DIR)
        dst = Path(OUTPUT_DIR) / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        success += 1
    return success


def main():
    print("=" * 60)
    print(f"  目标目录: {RESOURCES_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    enc_ok = decrypt_enc_files()
    plain_ok = copy_plain_files()

    print("\n" + "=" * 60)
    if enc_ok == 0 and plain_ok == 0:
        print("没有需要处理的文件。")
    else:
        print(f"✅ 完成！解密 .enc: {enc_ok}, 复制明文: {plain_ok}")
        print(f"   输出目录: {OUTPUT_DIR}")
        verify()
    print("=" * 60)


def verify():
    """验证输出完整性。"""
    missing = []
    for f in RESOURCES_DIR.rglob("*"):
        if f.name.endswith('.enc') or not f.is_file():
            continue
        rel = f.relative_to(RESOURCES_DIR)
        dst = Path(OUTPUT_DIR) / rel
        if not dst.exists():
            missing.append(str(rel))

    if missing:
        print(f"\n⚠️  缺失 {len(missing)} 个文件:")
        for m in missing[:5]:
            print(f"    ❌ {m}")
        if len(missing) > 5:
            print(f"    ... 还有 {len(missing)-5} 个")
    else:
        total = sum(1 for _ in Path(OUTPUT_DIR).rglob("*") if _.is_file())
        print(f"\n✅ 完整性验证通过！输出目录共 {total} 个文件。")


if __name__ == "__main__":
    main()
