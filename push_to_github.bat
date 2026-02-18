@echo off
REM Replace YOUR_GITHUB_USERNAME with your GitHub username (e.g. zhangsan)
REM Run this after creating a new empty repo on https://github.com/new

set REPO=ndirs_predictor
set USER=YOUR_GITHUB_USERNAME

git remote remove origin 2>nul
git remote add origin https://github.com/%USER%/%REPO%.git
git push -u origin main

pause
