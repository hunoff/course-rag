"""Demo 包。

只有 `demo/presenters.py` 是纯函数(可被 pytest 直接测);
`demo/streamlit_app.py` 需要装 streamlit 才能跑,所以不在包初始化时导入它 ——
否则 `import demo.presenters` 会连带要求 streamlit 已安装。
"""
