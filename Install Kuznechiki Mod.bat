@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ================================================================
echo   Anchorage Kuznechiki (NHL 24 PC) — Полная установка мода
echo ================================================================
echo.
echo Убедитесь, что NHL 24 и shadPS4 полностью закрыты!
echo Автоматически будут созданы бэкапы в user\mods_backup\kuznechiki_mod\
echo.

where python >nul 2>nul
if %errorlevel%==0 (
    set "PY=python"
) else (
    where py >nul 2>nul
    if %errorlevel%==0 (
        set "PY=py -3"
    ) else (
        echo [ОШИБКА] Python 3 не найден в PATH. Установите Python 3.10+.
        pause
        exit /b 1
    )
)

%PY% -u "%~dp0tools\kuznechiki_mod\install_kuznechiki_complete.py" --game-dir "%~dp0" %*
if %errorlevel% neq 0 (
    echo.
    echo [ОШИБКА] Установка завершилась с ошибкой (код %errorlevel%).
    echo Измененные этапы откатываются автоматически из бэкапа.
    pause
    exit /b %errorlevel%
)

echo.
echo Установка успешно завершена! Можно запускать NHL 24.
pause
