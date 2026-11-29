#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
# -*- coding: utf-8 -*-
"""
启动脚本 - 因子挖掘系统前端界面
Author: System Generated
Date: 2024
"""

import subprocess
import sys
import os

def main():
    """启动Streamlit界面"""
    print("🚀 启动因子挖掘系统前端界面...")
    
    # 检查是否安装了streamlit
    try:
        import streamlit
        print("✅ Streamlit已安装")
    except ImportError:
        print("❌ 未安装Streamlit，请先运行：pip install -r requirements.txt")
        return
    
    # 启动streamlit应用
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "factor_mining_interface.py",
            "--server.port=8501",
            "--server.address=localhost"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ 启动失败: {e}")
    except KeyboardInterrupt:
        print("\n👋 用户中断，系统退出")

if __name__ == "__main__":
    main() 