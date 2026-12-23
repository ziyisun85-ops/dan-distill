@echo off
setlocal
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -I -X utf8 check_wechat.py
if errorlevel 1 goto failed
if /i "%~1"=="--check" exit /b 0
call codex.cmd -c "mcp_servers.wechat={command='G:/Code/Ai-chat/.venv/Scripts/python.exe',args=['-I','-X','utf8','G:/Code/Ai-chat/wechat_vision_mcp.py','--transport','stdio','--log-level','WARNING'],startup_timeout_sec=30,tool_timeout_sec=120,enabled_tools=['wechat_get_recent_sessions','wechat_check_new_messages','wechat_get_chat_history','wechat_send_message'],tools.wechat_send_message.approval_mode='prompt'}"
if not errorlevel 1 exit /b 0
:failed
if /i not "%~1"=="--check" pause
exit /b 1
