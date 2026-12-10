@echo off
REM ============================================================
REM  CourseRAG unified runner (Windows CMD / double-click)
REM
REM  Usage:
REM    run check              test DeepSeek key connectivity
REM    run key                interactive key setup
REM    run index              rebuild vector index
REM    run eval               end-to-end eval, 3 modes compared
REM    run retrieval          retrieval-layer eval, 3 modes compared
REM    run calibrate          calibrate gate thresholds per mode
REM    run agent              agent A/B eval (langgraph vs lightweight)
REM    run mcp                MCP server self-check (list tools via stdio)
REM    run models             model selection compare (flash / pro / no-thinking)
REM    run bench              vector scan benchmark (python loop vs numpy)
REM    run demo               interactive web demo (Streamlit, port 8501)
REM    run server             start FastAPI on port 8000
REM    run test               run pytest
REM ============================================================

setlocal
cd /d "%~dp0"

set "PY="
if exist "C:\Users\10427\.workbuddy\binaries\python\envs\default\Scripts\python.exe" (
    set "PY=C:\Users\10427\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
) else (
    where python >nul 2>nul && set "PY=python"
)

if "%PY%"=="" (
    echo [ERROR] No usable Python interpreter found.
    echo Check if C:\Users\10427\.workbuddy\binaries\python\envs\default exists
    pause
    exit /b 1
)

set "CMD=%~1"
if "%CMD%"=="" goto usage

if "%CMD%"=="check" goto do_check
if "%CMD%"=="key" goto do_key
if "%CMD%"=="index" goto do_index
if "%CMD%"=="eval" goto do_eval
if "%CMD%"=="retrieval" goto do_retrieval
if "%CMD%"=="calibrate" goto do_calibrate
if "%CMD%"=="agent" goto do_agent
if "%CMD%"=="mcp" goto do_mcp
if "%CMD%"=="models" goto do_models
if "%CMD%"=="bench" goto do_bench
if "%CMD%"=="demo" goto do_demo
if "%CMD%"=="server" goto do_server
if "%CMD%"=="test" goto do_test

echo [ERROR] Unknown command: %CMD%
echo Available: check / key / index / eval / retrieval / calibrate / agent / mcp / models / bench / demo / server / test
pause
exit /b 1

:do_check
"%PY%" scripts\setup_key.py --check
goto end

:do_key
"%PY%" scripts\setup_key.py
goto end

:do_index
"%PY%" -m scripts.build_index
goto end

:do_eval
"%PY%" -m eval.run_eval --compare
goto end

:do_retrieval
"%PY%" -m eval.run_retrieval_eval --compare
goto end

:do_calibrate
"%PY%" -m eval.calibrate_per_mode
goto end

:do_agent
"%PY%" -m eval.run_agent_ab
goto end

:do_mcp
"%PY%" -m app.mcp_client
goto end

:do_models
"%PY%" -m eval.run_model_compare
goto end

:do_bench
"%PY%" -m eval.bench_vector
goto end

:do_demo
REM Streamlit 没装时 python 会直接报 ModuleNotFoundError,这里补一句提示
"%PY%" -m streamlit run demo\streamlit_app.py --server.port 8501
if errorlevel 1 echo [HINT] streamlit not installed? pip install streamlit
goto end

:do_server
"%PY%" -m uvicorn app.main:app --reload --port 8000
goto end

:do_test
"%PY%" -m pytest -q
goto end

:usage
echo.
echo CourseRAG available commands:
echo   run check        test DeepSeek key connectivity
echo   run key          configure DeepSeek key (interactive)
echo   run index        rebuild vector index
echo   run eval         end-to-end eval, 3 modes compared
echo   run retrieval    retrieval-layer eval, 3 modes compared
echo   run calibrate    calibrate gate thresholds per mode
echo   run agent        agent A/B eval (langgraph vs lightweight)
echo   run mcp          MCP server self-check
echo   run models       model selection compare
echo   run bench        vector scan benchmark (python vs numpy)
echo   run demo         interactive web demo (Streamlit)
echo   run server       start FastAPI service
echo   run test         run unit tests
echo.
echo Interpreter: %PY%
echo.
pause
goto end

:end
endlocal
