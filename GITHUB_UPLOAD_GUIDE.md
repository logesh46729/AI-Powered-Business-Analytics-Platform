# Publish this project on GitHub

1. Sign in to GitHub and create a new repository.
2. Repository name: `AI-Powered-Business-Analytics-Platform`.
3. Description: `Customer churn prediction using FT-Transformer, XGBoost, stacking ensemble learning, and Streamlit.`
4. Choose Public if you want to share it on your resume. Do not initialize with another README, license, or .gitignore because this folder already contains them.
5. Open a terminal in this project folder and run:

```bash
git init
git add .
git status
git commit -m "Initial commit: AI-powered business analytics platform"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/AI-Powered-Business-Analytics-Platform.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username. If Git asks you to authenticate, complete the browser/device sign-in prompt. Do not put a password or personal access token directly into the remote URL.

Before `git commit`, inspect `git status` and confirm that no private dataset, `.env` file, credentials, virtual environment, or generated personal/customer data is staged.
