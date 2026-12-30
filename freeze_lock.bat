@echo off
REM [overhaul 18.6] After ONE clean, working install run this to pin every version that is known to work together.
REM Restore later with:  python -m pip install -r requirements.lock
python -m pip freeze > "%~dp0requirements.lock"
echo Wrote requirements.lock
